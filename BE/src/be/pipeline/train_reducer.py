import json
import os
import sqlite3
import time
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import feather
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from be.config import settings
from be.infrastructure.metadata_db import (
    build_clusters_metadata,
    build_metadata_db,
    save_clusters_json,
)

INPUT_FILE = settings.RAW_EMBEDDINGS_PATH
REDUCER_MODEL_PATH = settings.REDUCER_MODEL_PATH
PCA_META_PATH = settings.PCA_META_PATH
VIZ_DATA_PATH = settings.VIZ_DATA_PATH
METADATA_DB_PATH = settings.METADATA_DB_PATH
CLUSTERS_PATH = settings.CLUSTERS_PATH


def _load_embeddings_float32(col: pa.ChunkedArray) -> np.ndarray:
    arr = col.combine_chunks()
    n_rows = len(arr)
    if n_rows == 0:
        return np.empty((0, 0), dtype=np.float32)
    if pa.types.is_fixed_size_list(arr.type):
        emb_dim = arr.type.list_size
    else:
        emb_dim = len(arr[0].as_py())
    flat = arr.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    return flat.reshape(n_rows, emb_dim).copy()


def _resolve_normalization(mode: str, median_norm: float) -> str:
    """Wyznacza efektywną strategię normalizacji wewnątrz Pipeline."""
    normalized_mode = mode.strip().lower()
    is_unit_norm = 0.95 <= median_norm <= 1.05

    if normalized_mode == "auto":
        if is_unit_norm:
            print(
                f"[INFO] EMBEDDING_NORM=auto: wykryto znormalizowane wektory wejściowe "
                f"(mediana normy={median_norm:.4f}) -> używam Normalizer(l2) w Pipeline."
            )
            return "l2"
        if median_norm < 0.95:
            print(
                f"[WARN] EMBEDDING_NORM=auto: nietypowo niska mediana normy ({median_norm:.4f}) "
                "-> pomijam normalizację (effective_norm='none')."
            )
        else:
            print(
                f"[INFO] EMBEDDING_NORM=auto: wykryto surowe wektory CLIP "
                f"(mediana normy={median_norm:.4f}) -> czyste PCA bez normalizacji."
            )
        return "none"

    if normalized_mode in ("l2", "standard"):
        return normalized_mode

    if normalized_mode == "none":
        if is_unit_norm:
            print(
                f"[WARN] EMBEDDING_NORM=none, ale wejściowy plik Parquet wygląda na "
                f"wcześniej znormalizowany L2 (mediana normy={median_norm:.4f})."
            )
        return "none"

    raise ValueError(
        f"Nieobsługiwana wartość EMBEDDING_NORM={mode!r}. "
        "Dozwolone: 'auto', 'none', 'l2', 'standard'."
    )


def _build_reducer_pipeline(effective_norm: str, pca: PCA) -> Pipeline:
    """Buduje Pipeline scikit-learn z opcjonalną normalizacją i redukcją PCA."""
    if effective_norm == "l2":
        return Pipeline([("normalizer", Normalizer(norm="l2")), ("pca", pca)])
    if effective_norm == "standard":
        return Pipeline([("scaler", StandardScaler()), ("pca", pca)])
    return Pipeline([("pca", pca)])


def _pad_coords_3d(coords: np.ndarray) -> np.ndarray:
    """Upewnia się, że współrzędne mają dokładnie 3 kolumny (uzupełnia zerami przy < 3 próbkach)."""
    if coords.shape[1] >= 3:
        return coords[:, :3].astype(np.float32, copy=False)
    padded = np.zeros((coords.shape[0], 3), dtype=np.float32)
    padded[:, : coords.shape[1]] = coords
    return padded


def _compute_silhouette_3d(coords_3d: np.ndarray, labels: np.ndarray) -> float | None:
    """Oblicza Silhouette Score w przestrzeni 3D na próbce maks. 5000 punktów."""
    n_samples = len(coords_3d)
    if n_samples < 3 or len(np.unique(labels)) < 2:
        return None

    sample_size = min(5000, n_samples)
    if sample_size < n_samples:
        rng = np.random.default_rng(42)
        indices = rng.choice(n_samples, size=sample_size, replace=False)
        sample_coords = coords_3d[indices]
        sample_labels = labels[indices]
    else:
        sample_coords = coords_3d
        sample_labels = labels

    n_unique = len(np.unique(sample_labels))
    if not (2 <= n_unique < len(sample_coords)):
        return None

    return float(silhouette_score(sample_coords, sample_labels))


def _load_existing_atlas_mappings(db_path: Path) -> dict[str, tuple[int, int]]:
    """Odczytuje istniejące mapowania atlasów WebP przed przebudową bazy."""
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
        try:
            rows = conn.execute(
                """
                SELECT image_path, atlas_id, tile_index
                FROM samples
                WHERE atlas_id >= 0 AND tile_index >= 0;
                """
            ).fetchall()
            return {str(row[0]): (int(row[1]), int(row[2])) for row in rows}
        finally:
            conn.close()
    except sqlite3.Error as err:
        print(f"[WARN] Nie udało się odczytać istniejących mapowań atlasów: {err}")
        return {}


def _save_json_atomic(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Brak pliku embeddingów: {INPUT_FILE}. "
            "Uruchom najpierw python -m be.pipeline.extract_features."
        )

    REDUCER_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Wczytywanie scalonych wektorów z {INPUT_FILE}...")
    start_time = time.perf_counter()

    table = pq.read_table(INPUT_FILE)
    print(
        f"[INFO] Załadowano {table.num_rows} wektorów w {time.perf_counter() - start_time:.1f} s."
    )

    embeddings = _load_embeddings_float32(table.column("embedding"))
    n_samples, n_features = embeddings.shape
    if n_samples == 0:
        raise ValueError(f"Plik {INPUT_FILE} nie zawiera żadnych próbek.")

    norms = np.linalg.norm(embeddings, axis=1)
    median_norm = float(np.median(norms))

    mode = settings.EMBEDDING_NORM
    effective_norm = _resolve_normalization(mode, median_norm)

    # ---------------------------------------------------------
    # ZADANIE GŁÓWNE: PCA 3D (Pipeline dla FastAPI)
    # ---------------------------------------------------------
    pca_components = max(1, min(settings.PCA_COMPONENTS, n_samples, n_features))
    pca = PCA(n_components=pca_components, random_state=42)
    reducer = _build_reducer_pipeline(effective_norm, pca)

    print(
        f"[INFO] Trening potoku PCA {pca_components}D "
        f"(EMBEDDING_NORM={mode}, effective_norm={effective_norm}, "
        f"input_median_norm={median_norm:.4f})..."
    )
    t0 = time.perf_counter()
    coords_raw = reducer.fit_transform(embeddings).astype(np.float32, copy=False)
    coords_3d = _pad_coords_3d(coords_raw)
    print(f"[SUKCES] Redukcja PCA 3D zakończona w {time.perf_counter() - t0:.2f} s.")

    evr = pca.explained_variance_ratio_
    total_evr = float(np.sum(evr))
    evr_details = ", ".join(
        f"PC{i + 1}={ratio * 100:.2f}%" for i, ratio in enumerate(evr)
    )
    print(
        f"[METRYKI] Wyjaśniona wariancja PCA: {evr_details} | Suma={total_evr * 100:.2f}%"
    )

    # ---------------------------------------------------------
    # KLASTERYZACJA (na pełnych 512D cechach CLIP, nie na 3D PCA!)
    # ---------------------------------------------------------
    n_clusters = min(settings.N_CLUSTERS, max(1, n_samples))
    if len(reducer.steps) > 1:
        cluster_input = (
            reducer[:-1].transform(embeddings).astype(np.float32, copy=False)
        )
    else:
        cluster_input = embeddings

    print(
        f"[INFO] Klasteryzacja MiniBatchKMeans w {cluster_input.shape[1]}D "
        f"(n_clusters={n_clusters})..."
    )
    t_km = time.perf_counter()
    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=42,
        batch_size=4096,
        n_init=3,
    ).fit(cluster_input)
    clusters = km.labels_.astype(np.uint16)
    save_clusters_json(build_clusters_metadata(clusters, n_clusters), CLUSTERS_PATH)
    print(
        f"[SUKCES] Zapisano klastry ({CLUSTERS_PATH.name}) w {time.perf_counter() - t_km:.2f} s."
    )

    sil_score = _compute_silhouette_3d(coords_3d, clusters)
    if sil_score is not None:
        print(f"[METRYKI] Silhouette Score (3D, próbka<=5000): {sil_score:.4f}")
    else:
        print("[METRYKI] Silhouette Score (3D): pominięto (zbyt mało próbek/klastrów)")

    print("[INFO] Zapisywanie modelu i metadanych PCA na dysk (dla FastAPI)...")
    tmp_model_path = REDUCER_MODEL_PATH.with_suffix(".pkl.tmp")
    joblib.dump(reducer, tmp_model_path)
    os.replace(tmp_model_path, REDUCER_MODEL_PATH)

    pca_meta = {
        "reducer_type": "pca",
        "n_components": int(pca.n_components_),
        "embedding_norm_config": mode,
        "effective_norm": effective_norm,
        "input_median_norm": round(median_norm, 4),
        "explained_variance_ratio": [float(x) for x in evr],
        "total_explained_variance": total_evr,
        "silhouette_3d": float(sil_score) if sil_score is not None else None,
        "n_samples": int(n_samples),
        "n_clusters": int(n_clusters),
    }
    _save_json_atomic(pca_meta, PCA_META_PATH)
    print(f"[SUKCES] Zapisano metadane PCA: {PCA_META_PATH}")

    # ---------------------------------------------------------
    # ZACHOWANIE ISTNIEJĄCYCH ATLASÓW WEBP
    # ---------------------------------------------------------
    image_paths = table.column("image_path").to_pylist()
    atlas_ids = np.full(n_samples, -1, dtype=np.int32)
    tile_indices = np.full(n_samples, -1, dtype=np.int32)

    has_atlases = settings.ATLASES_DIR.exists() and any(
        settings.ATLASES_DIR.glob("atlas_*.webp")
    )
    if METADATA_DB_PATH.exists() and has_atlases:
        atlas_mappings = _load_existing_atlas_mappings(METADATA_DB_PATH)
        if atlas_mappings:
            restored_count = 0
            for i, img_path in enumerate(image_paths):
                mapped = atlas_mappings.get(str(img_path))
                if mapped is not None:
                    atlas_ids[i], tile_indices[i] = mapped
                    restored_count += 1
            print(
                f"[INFO] Zachowano istniejące mapowania atlasów WebP dla "
                f"{restored_count}/{n_samples} próbek."
            )

    # ---------------------------------------------------------
    # PEŁNE METADANE -> SQLite + FTS5 (pobierane leniwie po kliknięciu)
    # ---------------------------------------------------------
    print(
        f"[INFO] Budowanie bazy metadanych SQLite + FTS5 ({METADATA_DB_PATH.name})..."
    )
    t_db = time.perf_counter()
    build_metadata_db(
        db_path=METADATA_DB_PATH,
        sample_ids=table.column("sample_idx").to_pylist(),
        image_paths=image_paths,
        categories=table.column("category").to_pylist(),
        captions=table.column("caption").to_pylist(),
        xs=coords_3d[:, 0],
        ys=coords_3d[:, 1],
        zs=coords_3d[:, 2],
        clusters=clusters,
        atlas_ids=atlas_ids,
        tile_indices=tile_indices,
    )
    db_mb = METADATA_DB_PATH.stat().st_size / (1024**2)
    print(
        f"[SUKCES] Zapisano {METADATA_DB_PATH.name} ({db_mb:.1f} MB) w {time.perf_counter() - t_db:.1f} s."
    )

    # ---------------------------------------------------------
    # LEKKI PLIK ARROW DLA FRONTENDU (tylko x, y, z, cluster, atlas_id, tile_index)
    # ---------------------------------------------------------
    print("[INFO] Zapisywanie lekkiego pliku Arrow dla frontendu...")
    viz_table = pa.table(
        {
            "x": pa.array(coords_3d[:, 0], type=pa.float32()),
            "y": pa.array(coords_3d[:, 1], type=pa.float32()),
            "z": pa.array(coords_3d[:, 2], type=pa.float32()),
            "cluster": pa.array(clusters, type=pa.uint16()),
            "atlas_id": pa.array(atlas_ids, type=pa.int32()),
            "tile_index": pa.array(tile_indices, type=pa.int32()),
        }
    )

    tmp_viz_path = VIZ_DATA_PATH.with_suffix(".arrow.tmp")
    feather.write_feather(viz_table, tmp_viz_path)
    os.replace(tmp_viz_path, VIZ_DATA_PATH)

    size_mb = VIZ_DATA_PATH.stat().st_size / (1024**2)
    print(
        f"[SUKCES] Zapisano lekki plik {VIZ_DATA_PATH.name} ({size_mb:.2f} MB). Backend jest gotowy do startu."
    )


if __name__ == "__main__":
    main()

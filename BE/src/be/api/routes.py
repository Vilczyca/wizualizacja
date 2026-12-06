import io
import json
import math
import sqlite3
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

import numpy as np
from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi import (
    Path as ApiPath,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError

from be.config import settings
from be.domain.schemas import (
    ClusterInfo,
    DatasetBounds,
    DatasetMetaResponse,
    FeatureIngestItemResponse,
    FeatureIngestRequest,
    FeatureIngestResponse,
    HealthResponse,
    SampleDetailResponse,
    UserSampleResponse,
)
from be.infrastructure.database import (
    UserSampleRecord,
    insert_user_sample,
    insert_user_samples_batch,
    list_user_samples,
    persist_features_to_parquet,
)
from be.infrastructure.image_index import build_file_index, resolve_image_path
from be.infrastructure.metadata_db import (
    SampleRecord,
    get_atlas_tile_by_image_path,
    get_dataset_bounds,
    get_sample_by_idx,
    search_samples_fts,
)
from be.services.ml_service import ml_service
from be.services.storage_service import StoredImageFiles, storage_service

router = APIRouter(prefix="/api")


def _to_response(record: UserSampleRecord) -> UserSampleResponse:
    image_url = f"/api/uploads/{record.filename}" if record.filename else ""
    thumb_url = f"/api/uploads/{record.thumb_filename}" if record.thumb_filename else ""
    return UserSampleResponse(
        id=record.id,
        x=record.x,
        y=record.y,
        z=record.z,
        category=record.category,
        caption=record.caption,
        image_url=image_url,
        thumb_url=thumb_url,
        created_at=record.created_at,
    )


def _to_sample_detail(record: SampleRecord) -> SampleDetailResponse:
    return SampleDetailResponse(
        idx=record.idx,
        sample_idx=record.sample_idx,
        image_path=record.image_path,
        image_url=f"/api/image?path={quote(record.image_path, safe='/')}",
        video_id=record.video_id,
        category=record.category,
        caption=record.caption,
        x=record.x,
        y=record.y,
        z=record.z,
        cluster=record.cluster,
        atlas_id=record.atlas_id,
        tile_index=record.tile_index,
    )


def _decode_and_store(raw_bytes: bytes) -> StoredImageFiles:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        return storage_service.save_image(img)


def _infer_stored_preview_with_features(
    filename: str,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    preview_path = settings.UPLOADS_DIR / filename
    with Image.open(preview_path) as preview_img:
        return ml_service.extract_and_project(preview_img)


def _load_clusters_list() -> list[dict]:
    if not settings.CLUSTERS_PATH.exists():
        return []
    return json.loads(settings.CLUSTERS_PATH.read_text(encoding="utf-8"))


def _load_pca_meta() -> dict[str, Any]:
    if not settings.PCA_META_PATH.exists():
        return {}
    try:
        data = json.loads(settings.PCA_META_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _count_atlases() -> int:
    if not settings.ATLASES_DIR.exists():
        return 0
    return sum(1 for _ in settings.ATLASES_DIR.glob("atlas_*.webp"))


def _collect_health_status() -> HealthResponse:
    atlas_count = _count_atlases()
    legacy_reducer_path = getattr(
        settings,
        "LEGACY_UMAP_MODEL_PATH",
        getattr(settings, "UMAP_MODEL_PATH", None),
    )
    reducer_exists = settings.REDUCER_MODEL_PATH.exists() or (
        legacy_reducer_path is not None and legacy_reducer_path.exists()
    )
    artifacts = {
        "viz_data": settings.VIZ_DATA_PATH.exists(),
        "metadata_db": settings.METADATA_DB_PATH.exists(),
        "clusters": settings.CLUSTERS_PATH.exists(),
        "reducer_model": reducer_exists,
        "atlases": atlas_count > 0,
        "user_features": settings.USER_FEATURES_PATH.exists(),
    }
    is_ok = (
        artifacts["viz_data"]
        and artifacts["metadata_db"]
        and artifacts["clusters"]
        and (artifacts["reducer_model"] or settings.MOCK_ML)
    )
    return HealthResponse(
        status="ok" if is_ok else "degraded",
        artifacts=artifacts,
        atlas_count=atlas_count,
        ml=ml_service.get_status(),
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Diagnostyka gotowości artefaktów i serwisu ML",
)
async def get_health():
    return await run_in_threadpool(_collect_health_status)


@router.get("/viz-data", summary="Pobranie lekkiej mapy punktów 3D (Apache Arrow)")
async def get_visualization_data():
    if not settings.VIZ_DATA_PATH.exists():
        raise HTTPException(
            status_code=404, detail="Plik wizualizacji nie został jeszcze wygenerowany."
        )

    return FileResponse(
        path=settings.VIZ_DATA_PATH,
        media_type="application/vnd.apache.arrow.file",
        filename="viz_data.arrow",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get(
    "/meta",
    response_model=DatasetMetaResponse,
    summary="Konfiguracja sceny 3D, atlasów i zakresów współrzędnych",
)
async def get_dataset_meta():
    if not settings.METADATA_DB_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Baza metadanych nie została jeszcze wygenerowana.",
        )

    total_points, bounds = await run_in_threadpool(get_dataset_bounds)
    clusters = await run_in_threadpool(_load_clusters_list)
    atlas_count = await run_in_threadpool(_count_atlases)
    pca_meta = await run_in_threadpool(_load_pca_meta)

    reducer_type = str(pca_meta.get("reducer_type") or "pca")
    raw_variance = pca_meta.get("explained_variance_ratio")
    pca_explained_variance = (
        [float(v) for v in raw_variance] if isinstance(raw_variance, list) else None
    )
    raw_silhouette = pca_meta.get("silhouette_3d")
    silhouette_3d: float | None = None
    if isinstance(raw_silhouette, int | float) and math.isfinite(float(raw_silhouette)):
        silhouette_3d = float(raw_silhouette)

    return DatasetMetaResponse(
        total_points=total_points,
        atlas_grid_size=settings.ATLAS_GRID_SIZE,
        atlas_tile_size=settings.ATLAS_TILE_SIZE,
        atlas_count=atlas_count,
        clusters_count=len(clusters),
        bounds=DatasetBounds(**bounds),
        reducer_type=reducer_type,
        pca_explained_variance=pca_explained_variance,
        silhouette_3d=silhouette_3d,
    )


@router.get(
    "/clusters",
    response_model=list[ClusterInfo],
    summary="Lista klastrów KMeans wraz z kolorami i liczebnością",
)
async def get_clusters():
    clusters = await run_in_threadpool(_load_clusters_list)
    return [ClusterInfo(**c) for c in clusters]


@router.get(
    "/samples/{idx}",
    response_model=SampleDetailResponse,
    summary="Pobranie pełnych metadanych pojedynczego punktu na żądanie",
)
async def get_sample_detail(
    idx: Annotated[int, ApiPath(ge=0, description="Indeks punktu w viz_data.arrow")],
):
    try:
        record = await run_in_threadpool(get_sample_by_idx, idx)
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail="Baza metadanych nie została jeszcze wygenerowana.",
        ) from e

    if record is None:
        raise HTTPException(
            status_code=404, detail="Nie znaleziono punktu o podanym indeksie."
        )

    return _to_sample_detail(record)


@router.get(
    "/search",
    response_model=list[SampleDetailResponse],
    summary="Wyszukiwanie pełnotekstowe (SQLite FTS5) po opisach, kategoriach i nazwach plików",
)
async def search_samples(
    q: Annotated[
        str, Query(min_length=1, max_length=200, description="Fraza wyszukiwania")
    ],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    cluster: Annotated[int | None, Query(ge=0)] = None,
):
    try:
        records = await run_in_threadpool(search_samples_fts, q, limit, offset, cluster)
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail="Baza metadanych nie została jeszcze wygenerowana.",
        ) from e
    except sqlite3.Error as e:
        raise HTTPException(
            status_code=400, detail=f"Błąd zapytania wyszukiwania: {e!s}"
        ) from e

    return [_to_sample_detail(record) for record in records]


@router.get(
    "/user-samples",
    response_model=list[UserSampleResponse],
    summary="Pobranie próbek dodanych przez użytkowników",
)
async def get_user_samples():
    """Zwraca listę wszystkich obrazów przesłanych przez użytkowników."""
    records = await run_in_threadpool(list_user_samples)
    return [_to_response(record) for record in records]


@router.post(
    "/infer",
    status_code=201,
    response_model=UserSampleResponse,
    summary="Inferencja i zapis nowej próbki",
)
async def infer_new_sample(
    file: Annotated[UploadFile, File(...)],
    caption: Annotated[str, Form()] = "",
    category: Annotated[str, Form()] = "",
):
    """Zapisuje nowy obraz, wylicza cechy CLIP i współrzędne PCA 3D oraz zapisuje je do bazy i pliku."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Przesłany plik nie jest obrazem.")

    image_bytes = await file.read()
    if len(image_bytes) > settings.MAX_IMAGE_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Plik za duży (max 10MB).")

    try:
        stored = await run_in_threadpool(_decode_and_store, image_bytes)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as e:
        raise HTTPException(
            status_code=400, detail="Uszkodzony lub nieobsługiwany format obrazu."
        ) from e

    try:
        embedding, coords = await run_in_threadpool(
            _infer_stored_preview_with_features, stored.filename
        )
    except (FileNotFoundError, RuntimeError) as e:
        await run_in_threadpool(
            storage_service.delete_files, stored.filename, stored.thumb_filename
        )
        raise HTTPException(status_code=503, detail=str(e)) from e
    except (ValueError, OSError) as e:
        await run_in_threadpool(
            storage_service.delete_files, stored.filename, stored.thumb_filename
        )
        raise HTTPException(
            status_code=500, detail=f"Błąd przetwarzania AI: {e!s}"
        ) from e

    x, y, z = float(coords[0]), float(coords[1]), float(coords[2])

    try:
        record = await run_in_threadpool(
            insert_user_sample,
            stored.sample_id,
            stored.filename,
            stored.thumb_filename,
            x,
            y,
            z,
            category[:100],
            caption[:500],
        )
        await run_in_threadpool(
            persist_features_to_parquet,
            [
                {
                    "id": record.id,
                    "category": record.category,
                    "caption": record.caption,
                    "x": record.x,
                    "y": record.y,
                    "z": record.z,
                    "embedding": embedding,
                    "created_at": record.created_at,
                }
            ],
        )
    except sqlite3.Error as e:
        await run_in_threadpool(
            storage_service.delete_files, stored.filename, stored.thumb_filename
        )
        raise HTTPException(
            status_code=500, detail="Błąd zapisu metadanych do bazy danych."
        ) from e
    except OSError as e:
        await run_in_threadpool(
            storage_service.delete_files, stored.filename, stored.thumb_filename
        )
        raise HTTPException(
            status_code=500, detail=f"Błąd zapisu wektora cech do pliku: {e!s}"
        ) from e

    return _to_response(record)


@router.post(
    "/features",
    status_code=201,
    response_model=FeatureIngestResponse,
    summary="Przesłanie wyekstrahowanych wektorów cech 512D -> projekcja PCA 3D -> zapis do pliku i bazy",
)
async def ingest_features(payload: FeatureIngestRequest):
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = np.asarray(
            [sample.embedding for sample in payload.samples], dtype=np.float32
        )
    if matrix.ndim != 2 or matrix.shape[1] != settings.EMBEDDING_DIM:
        raise HTTPException(
            status_code=422,
            detail=f"Oczekiwano wektorów o wymiarze {settings.EMBEDDING_DIM}.",
        )
    if not np.all(np.isfinite(matrix)):
        raise HTTPException(
            status_code=422,
            detail="Wektory cech nie mogą zawierać wartości NaN ani Inf.",
        )

    try:
        projected = await run_in_threadpool(ml_service.project_features, matrix)
    except (FileNotFoundError, RuntimeError) as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except (ValueError, OSError) as e:
        raise HTTPException(
            status_code=500, detail=f"Błąd projekcji cech: {e!s}"
        ) from e

    coords = np.asarray(projected, dtype=np.float32)
    batch_items: list[tuple[str, str, str, float, float, float, str, str]] = []
    for idx, sample in enumerate(payload.samples):
        sample_id = (
            sample.sample_id.strip()
            if sample.sample_id and sample.sample_id.strip()
            else uuid.uuid4().hex
        )
        batch_items.append(
            (
                sample_id,
                "",
                "",
                float(coords[idx, 0]),
                float(coords[idx, 1]),
                float(coords[idx, 2]),
                sample.category.strip()[:100],
                sample.caption.strip()[:500],
            )
        )

    try:
        records = await run_in_threadpool(insert_user_samples_batch, batch_items)
        parquet_records = [
            {
                "id": rec.id,
                "category": rec.category,
                "caption": rec.caption,
                "x": rec.x,
                "y": rec.y,
                "z": rec.z,
                "embedding": matrix[idx],
                "created_at": rec.created_at,
            }
            for idx, rec in enumerate(records)
        ]
        features_path = await run_in_threadpool(
            persist_features_to_parquet, parquet_records
        )
    except sqlite3.Error as e:
        raise HTTPException(
            status_code=500, detail="Błąd zapisu metadanych do bazy danych."
        ) from e
    except OSError as e:
        raise HTTPException(
            status_code=500, detail=f"Błąd zapisu wektorów cech do pliku: {e!s}"
        ) from e

    items = [
        FeatureIngestItemResponse(
            id=rec.id,
            x=rec.x,
            y=rec.y,
            z=rec.z,
            category=rec.category,
            caption=rec.caption,
            image_url=None,
            thumb_url=None,
            created_at=rec.created_at,
        )
        for rec in records
    ]

    return FeatureIngestResponse(
        count=len(items),
        features_file=features_path.name,
        items=items,
    )


@router.get(
    "/features/export",
    summary="Pobranie pliku Parquet z zapisanymi cechami i współrzędnymi próbek",
)
async def export_user_features():
    if not settings.USER_FEATURES_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Plik cech użytkowników nie został jeszcze utworzony.",
        )

    return FileResponse(
        path=settings.USER_FEATURES_PATH,
        media_type="application/vnd.apache.parquet",
        filename=settings.USER_FEATURES_PATH.name,
    )


@lru_cache(maxsize=1)
def _get_base_image_indexes() -> tuple[dict[str, Path], dict[str, Path]]:
    return build_file_index(settings.BASE_IMAGES_DIR.resolve())


def _validate_safe_rel_path(rel_path: str) -> str:
    if "\x00" in rel_path:
        raise HTTPException(status_code=403, detail="Niedozwolona ścieżka pliku.")

    normalized = rel_path.replace("\\", "/").strip()
    segments = [seg for seg in normalized.split("/") if seg and seg != "."]
    if ".." in normalized.split("/"):
        raise HTTPException(status_code=403, detail="Niedozwolona ścieżka pliku.")

    clean_rel = normalized.lstrip("/")
    if not clean_rel or not segments:
        raise HTTPException(status_code=400, detail="Pusta ścieżka obrazu.")

    base_dir = settings.BASE_IMAGES_DIR.resolve()
    candidate = (base_dir / clean_rel).resolve()
    if not candidate.is_relative_to(base_dir):
        raise HTTPException(status_code=403, detail="Niedozwolona ścieżka pliku.")

    return clean_rel


def _find_base_image_on_disk(clean_rel: str) -> Path | None:
    if not settings.BASE_IMAGES_DIR.exists():
        return None

    base_dir = settings.BASE_IMAGES_DIR.resolve()
    candidate = (base_dir / clean_rel).resolve()
    if not candidate.is_relative_to(base_dir):
        raise HTTPException(status_code=403, detail="Niedozwolona ścieżka pliku.")

    if candidate.is_file():
        return candidate

    suffix_index, basename_index = _get_base_image_indexes()
    resolved = resolve_image_path(clean_rel, suffix_index, basename_index)
    if resolved is not None and resolved.is_file():
        return resolved

    return None


def _render_base_preview(image_path: Path) -> bytes:
    with Image.open(image_path) as img:
        draft_dim = settings.BASE_PREVIEW_MAX_WIDTH * 2
        img.draft("RGB", (draft_dim, draft_dim))
        rgb_img = ImageOps.exif_transpose(img).convert("RGB")
        rgb_img.thumbnail(
            (settings.BASE_PREVIEW_MAX_WIDTH, settings.BASE_PREVIEW_MAX_WIDTH),
            resample=Image.Resampling.LANCZOS,
        )
        buffer = io.BytesIO()
        rgb_img.save(buffer, format="WEBP", quality=85, method=4)
        return buffer.getvalue()


def _extract_atlas_tile(atlas_path: Path, tile_index: int) -> bytes | None:
    grid_size = settings.ATLAS_GRID_SIZE
    tile_size = settings.ATLAS_TILE_SIZE
    if tile_index < 0 or tile_index >= grid_size * grid_size:
        return None

    col = tile_index % grid_size
    row = tile_index // grid_size
    left = col * tile_size
    top = row * tile_size
    box = (left, top, left + tile_size, top + tile_size)

    with Image.open(atlas_path) as atlas_img:
        if left + tile_size > atlas_img.width or top + tile_size > atlas_img.height:
            return None
        tile = atlas_img.crop(box)
        buffer = io.BytesIO()
        tile.save(buffer, format="WEBP", quality=90, method=4)
        return buffer.getvalue()


@router.get("/image", summary="Pobranie podglądu kadru ze zbioru bazowego")
async def get_base_image(
    path: Annotated[
        str,
        Query(
            min_length=1,
            max_length=512,
            description="Względna ścieżka obrazu z kolumny image_path",
        ),
    ],
):
    """Zwraca pojedynczy zrzut ekranu przeskalowany do formatu WebP lub kafelek z atlasu."""
    clean_rel = _validate_safe_rel_path(path)
    resolved_path = await run_in_threadpool(_find_base_image_on_disk, clean_rel)

    if resolved_path is not None:
        try:
            webp_bytes = await run_in_threadpool(_render_base_preview, resolved_path)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as e:
            raise HTTPException(
                status_code=500, detail="Błąd odczytu lub konwersji pliku obrazu."
            ) from e

        return Response(
            content=webp_bytes,
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=86400, immutable"},
        )

    tile_info = await run_in_threadpool(get_atlas_tile_by_image_path, path)
    if tile_info is not None:
        atlas_id, tile_index = tile_info
        atlas_path = settings.ATLASES_DIR / f"atlas_{atlas_id:04d}.webp"
        if atlas_path.is_file():
            try:
                tile_bytes = await run_in_threadpool(
                    _extract_atlas_tile, atlas_path, tile_index
                )
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as e:
                raise HTTPException(
                    status_code=500, detail="Błąd odczytu kafelka z atlasu."
                ) from e

            if tile_bytes is not None:
                return Response(
                    content=tile_bytes,
                    media_type="image/webp",
                    headers={"Cache-Control": "public, max-age=86400, immutable"},
                )

    raise HTTPException(status_code=404, detail="Nie znaleziono wskazanego obrazu.")

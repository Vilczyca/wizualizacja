from be.config import settings  # noqa: I001

import hashlib
import json
from pathlib import Path
from typing import Any, Self

import joblib
import numpy as np
from PIL import Image

from be.services.feature_extractor import ClipFeatureExtractor, resolve_device


class MLService:
    """Singleton obsługujący ekstrakcję cech CLIP oraz projekcję 3D."""

    _instance: "MLService | None" = None

    initialized: bool
    mock_mode: bool
    reducer: Any | None
    reducer_path: Path | None
    extractor: ClipFeatureExtractor | None
    last_error: str | None

    def __new__(cls) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.initialized = False
            cls._instance.mock_mode = settings.MOCK_ML
            cls._instance.reducer = None
            cls._instance.reducer_path = None
            cls._instance.extractor = None
            cls._instance.last_error = None
        return cls._instance

    def _load_reducer_from_path(self, path: Path) -> bool:
        try:
            self.reducer = joblib.load(path)
            self.reducer_path = path
            self.last_error = None
            return True
        except (
            OSError,
            ValueError,
            RuntimeError,
            EOFError,
            TypeError,
            AttributeError,
            ImportError,
        ) as exc:
            msg = f"Nie udało się wczytać reduktora {path}: {exc}"
            self.reducer = None
            self.reducer_path = None
            self.last_error = msg
            print(f"[WARN] {msg}")
            return False

    def _try_load_reducer(self) -> bool:
        if settings.REDUCER_MODEL_PATH.is_file():
            return self._load_reducer_from_path(settings.REDUCER_MODEL_PATH)

        if settings.LEGACY_UMAP_MODEL_PATH.is_file():
            print(
                f"[WARN] Nie znaleziono {settings.REDUCER_MODEL_PATH.name}; "
                f"używam starszego reduktora UMAP: {settings.LEGACY_UMAP_MODEL_PATH}."
            )
            return self._load_reducer_from_path(settings.LEGACY_UMAP_MODEL_PATH)

        self.reducer = None
        self.reducer_path = None
        if not self.mock_mode:
            msg = (
                f"Brak wytrenowanego reduktora ({settings.REDUCER_MODEL_PATH} ani "
                f"{settings.LEGACY_UMAP_MODEL_PATH}). Uruchom python -m be.pipeline.train_reducer."
            )
            self.last_error = msg
            print(f"[WARN] {msg}")
        return False

    def initialize(self, load_clip: bool = False) -> None:
        """Inicjalizuje serwis ML bez blokowania startu serwera przy braku modeli."""
        self.mock_mode = settings.MOCK_ML
        if not self.initialized:
            self.last_error = None
            self._try_load_reducer()

        if (
            load_clip
            and not self.mock_mode
            and (self.extractor is None or self.extractor.model is None)
        ):
            try:
                if self.extractor is None:
                    self.extractor = ClipFeatureExtractor()
                self.extractor.load()
            except (OSError, RuntimeError) as exc:
                msg = f"Nie udało się załadować modelu CLIP: {exc}"
                self.last_error = msg
                print(f"[WARN] {msg}")

        self.initialized = True

    def extract_image_feature(self, image: Image.Image) -> np.ndarray:
        """Zwraca wektor 1D (512,) typu np.float32 dla pojedynczego obrazu."""
        if self.mock_mode:
            thumb = image.convert("RGB").resize((32, 32))
            digest = hashlib.sha256(thumb.tobytes()).digest()
            seed = int.from_bytes(digest[:8], "big")
            return np.random.default_rng(seed).standard_normal(
                settings.EMBEDDING_DIM, dtype=np.float32
            )

        if self.extractor is None:
            self.extractor = ClipFeatureExtractor()
        if self.extractor.model is None or self.extractor.processor is None:
            self.extractor.load()

        return self.extractor.extract_pil([image])[0]

    def project_features(self, vectors: np.ndarray) -> np.ndarray:
        """Rzutuje wektory (512,) lub (N, 512) do przestrzeni 3D (N, 3) float32."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            if arr.shape[0] != settings.EMBEDDING_DIM:
                raise ValueError(
                    f"Oczekiwano wektora o wymiarze {settings.EMBEDDING_DIM}, "
                    f"otrzymano {arr.shape}."
                )
            arr = arr.reshape(1, settings.EMBEDDING_DIM)
        elif arr.ndim == 2:
            if arr.shape[1] != settings.EMBEDDING_DIM:
                raise ValueError(
                    f"Oczekiwano macierzy (N, {settings.EMBEDDING_DIM}), "
                    f"otrzymano {arr.shape}."
                )
        else:
            raise ValueError(
                f"Oczekiwano tablicy 1D lub 2D o wymiarze cech {settings.EMBEDDING_DIM}, "
                f"otrzymano {arr.ndim}D {arr.shape}."
            )

        if arr.shape[0] == 0:
            return np.empty((0, settings.PCA_COMPONENTS), dtype=np.float32)

        if self.reducer is not None:
            reduced = self.reducer.transform(arr)
            return np.asarray(reduced, dtype=np.float32)

        if self.mock_mode:
            return (arr[:, :3] * 5.0).astype(np.float32)

        if self._try_load_reducer() and self.reducer is not None:
            reduced = self.reducer.transform(arr)
            return np.asarray(reduced, dtype=np.float32)

        raise RuntimeError(
            f"Brak modelu reduktora ({settings.REDUCER_MODEL_PATH}). "
            "Uruchom skrypt python -m be.pipeline.train_reducer przed inferencją."
        )

    def extract_and_project(
        self, image: Image.Image
    ) -> tuple[np.ndarray, tuple[float, float, float]]:
        """Ekstrahuje wektor 512D oraz wyznacza jego współrzędne 3D (x, y, z)."""
        vector = self.extract_image_feature(image)
        projected = self.project_features(vector)[0]
        return vector, (float(projected[0]), float(projected[1]), float(projected[2]))

    def infer_image(self, image: Image.Image) -> tuple[float, float, float]:
        """Zwraca współrzędne 3D (x, y, z) dla przekazanego obrazu."""
        return self.extract_and_project(image)[1]

    def get_status(self) -> dict[str, Any]:
        """Zwraca słownik diagnostyczny bieżącego stanu serwisu ML."""
        pca_meta: dict[str, Any] | None = None
        if settings.PCA_META_PATH.is_file():
            try:
                pca_meta = json.loads(
                    settings.PCA_META_PATH.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                pca_meta = None

        return {
            "initialized": self.initialized,
            "mock_ml": self.mock_mode,
            "reducer_loaded": self.reducer is not None,
            "reducer_path": str(self.reducer_path) if self.reducer_path else None,
            "clip_loaded": (
                self.extractor is not None and self.extractor.model is not None
            ),
            "device": (self.extractor.device if self.extractor else resolve_device()),
            "pca_meta": pca_meta,
            "last_error": self.last_error,
        }


ml_service = MLService()

import os
from pathlib import Path

BE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BE_ROOT.parent


def _load_dotenv(env_path: Path) -> None:
    """Wczytuje zmienne środowiskowe z pliku .env bez nadpisywania istniejących."""
    if not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue

        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]

        os.environ.setdefault(key, value)


_load_dotenv(PROJECT_ROOT / ".env")
_load_dotenv(BE_ROOT / ".env")


def _get_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw and raw.strip() else default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw and raw.strip() else default


def _resolve_path(env_name: str, default_path: Path) -> Path:
    """Rozwiązuje ścieżkę z env niezależnie od cwd (względem cwd jeśli istnieje, inaczej BE_ROOT)."""
    raw = os.getenv(env_name)
    if not raw or not raw.strip():
        return default_path

    candidate = Path(raw.strip()).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()

    cwd_candidate = (Path.cwd() / candidate).resolve()
    if cwd_candidate.exists():
        return cwd_candidate

    project_candidate = (PROJECT_ROOT / candidate).resolve()
    if project_candidate.exists():
        return project_candidate

    return (BE_ROOT / candidate).resolve()


_ALLOWED_EMBEDDING_NORMS = ("auto", "none", "l2", "standard")


def _get_embedding_norm() -> str:
    norm = os.getenv("EMBEDDING_NORM", "auto").strip().lower() or "auto"
    if norm not in _ALLOWED_EMBEDDING_NORMS:
        raise ValueError(
            f"Nieprawidłowa wartość EMBEDDING_NORM={norm!r}. "
            f"Dozwolone: {', '.join(_ALLOWED_EMBEDDING_NORMS)}."
        )
    return norm


IS_CLOUD = "SPACE_ID" in os.environ
DEFAULT_BASE_DIR = Path("/app/data") if IS_CLOUD else (BE_ROOT / "data").resolve()
_RESOLVED_BASE_DIR = _resolve_path("VIZ_DATA_DIR", DEFAULT_BASE_DIR)
DEFAULT_HF_HOME = (
    Path("/app/cache")
    if IS_CLOUD
    else (_RESOLVED_BASE_DIR / "huggingface_cache").resolve()
)
_RESOLVED_HF_HOME = str(_resolve_path("HF_HOME", DEFAULT_HF_HOME))


class Settings:
    BASE_DIR: Path = _RESOLVED_BASE_DIR
    HF_HOME: str = _RESOLVED_HF_HOME

    DRY_RUN: bool = _get_bool("DRY_RUN", default=False)
    DRY_RUN_LIMIT: int = _get_int("DRY_RUN_LIMIT", default=2048)
    MOCK_ML: bool = _get_bool("MOCK_ML", default=False)

    BATCH_SIZE: int = _get_int("BATCH_SIZE", default=512)
    NUM_WORKERS: int = _get_int("NUM_WORKERS", default=6)
    PREFETCH_FACTOR: int = _get_int("PREFETCH_FACTOR", default=4)
    CHECKPOINT_FREQ: int = 1024 if DRY_RUN else 10240

    EMBEDDING_DIM: int = 512
    PCA_COMPONENTS: int = _get_int("PCA_COMPONENTS", default=3)
    EMBEDDING_NORM: str = _get_embedding_norm()

    UMAP_PCA_DIM: int = _get_int("UMAP_PCA_DIM", default=50)
    UMAP_N_NEIGHBORS: int = _get_int("UMAP_N_NEIGHBORS", default=30)
    UMAP_MIN_DIST: float = _get_float("UMAP_MIN_DIST", default=0.1)
    N_CLUSTERS: int = _get_int("N_CLUSTERS", default=40)

    RAW_DATA_DIR: Path = BASE_DIR / "raw_data"
    METADATA_CACHE_PATH: Path = BASE_DIR / (
        "metadata_cache_dry_run.parquet" if DRY_RUN else "metadata_cache.parquet"
    )
    CHECKPOINTS_DIR: Path = BASE_DIR / (
        "checkpoints_dry_run" if DRY_RUN else "checkpoints"
    )
    RAW_EMBEDDINGS_PATH: Path = BASE_DIR / (
        "raw_embeddings_dry_run.parquet" if DRY_RUN else "raw_embeddings.parquet"
    )
    REDUCER_MODEL_PATH: Path = (
        BASE_DIR
        / "models"
        / ("pca_reducer_dry_run.pkl" if DRY_RUN else "pca_reducer.pkl")
    )
    LEGACY_UMAP_MODEL_PATH: Path = (
        BASE_DIR
        / "models"
        / ("umap_reducer_dry_run.pkl" if DRY_RUN else "umap_reducer.pkl")
    )
    UMAP_MODEL_PATH: Path = REDUCER_MODEL_PATH
    PCA_META_PATH: Path = (
        BASE_DIR / "models" / ("pca_meta_dry_run.json" if DRY_RUN else "pca_meta.json")
    )
    VIZ_DATA_PATH: Path = BASE_DIR / (
        "viz_data_dry_run.arrow" if DRY_RUN else "viz_data.arrow"
    )
    METADATA_DB_PATH: Path = BASE_DIR / (
        "metadata_dry_run.db" if DRY_RUN else "metadata.db"
    )
    CLUSTERS_PATH: Path = BASE_DIR / (
        "clusters_dry_run.json" if DRY_RUN else "clusters.json"
    )
    UPLOADS_DIR: Path = BASE_DIR / "uploads"
    USER_DB_PATH: Path = BASE_DIR / "user_samples.db"
    USER_FEATURES_PATH: Path = BASE_DIR / (
        "user_features_dry_run.parquet" if DRY_RUN else "user_features.parquet"
    )
    PREVIEW_MAX_WIDTH: int = 1280
    THUMB_SIZE: tuple[int, int] = (128, 128)

    BASE_IMAGES_DIR: Path = RAW_DATA_DIR / (
        "eval_images" if DRY_RUN else "train_images"
    )
    ATLASES_DIR: Path = BASE_DIR / ("atlases_dry_run" if DRY_RUN else "atlases")
    ATLAS_GRID_SIZE: int = 32
    ATLAS_TILE_SIZE: int = 64
    BASE_PREVIEW_MAX_WIDTH: int = 800

    MAX_IMAGE_SIZE_MB: int = 10
    CORS_ORIGINS: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if origin.strip()
    )

    CLIP_MODEL_ID: str = "openai/clip-vit-base-patch32"
    DATASET_ID: str = "VideoGameBunny/Dataset"


settings = Settings()
os.environ["HF_HOME"] = settings.HF_HOME

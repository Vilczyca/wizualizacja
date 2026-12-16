import os
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image

from be.config import settings

os.environ["HF_HOME"] = str(settings.HF_HOME)

import torch
from transformers import CLIPModel, CLIPProcessor


def resolve_device(preferred: str | None = None) -> str:
    """Wyznacza docelowe urządzenie obliczeniowe PyTorch."""
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_hub_cache_dir(cache_dir: Path) -> str:
    """Mapuje katalog HF_HOME na podkatalog hub, jeśli repozytoria są w nim zapisane."""
    hub_dir = cache_dir / "hub"
    if cache_dir.name != "hub" and hub_dir.is_dir():
        return str(hub_dir)
    if cache_dir.is_dir() and any(cache_dir.glob("models--*")):
        return str(cache_dir)
    if (
        cache_dir.name != "hub"
        and cache_dir.resolve() == Path(settings.HF_HOME).resolve()
    ):
        return str(hub_dir)
    return str(cache_dir)


def load_clip_processor(
    model_id: str = settings.CLIP_MODEL_ID,
    cache_dir: str | Path = settings.HF_HOME,
) -> CLIPProcessor:
    """Ładuje procesor CLIP z lokalnego cache hub, z awaryjnym pobraniem online."""
    hub_cache_dir = _resolve_hub_cache_dir(Path(cache_dir))
    try:
        return CLIPProcessor.from_pretrained(
            model_id,
            cache_dir=hub_cache_dir,
            local_files_only=True,
        )
    except OSError:
        return CLIPProcessor.from_pretrained(
            model_id,
            cache_dir=hub_cache_dir,
            local_files_only=False,
        )


class ClipFeatureExtractor:
    """Ujednolicony ekstraktor surowych cech wizualnych CLIP (bez normalizacji L2)."""

    def __init__(
        self,
        model_id: str = settings.CLIP_MODEL_ID,
        device: str | None = None,
        cache_dir: str | Path = settings.HF_HOME,
    ) -> None:
        self.model_id = model_id
        self.device = resolve_device(device)
        self.cache_dir = Path(cache_dir)
        self.model: CLIPModel | None = None
        self.processor: CLIPProcessor | None = None

    def _load_pretrained(
        self,
        *,
        local_files_only: bool,
        dtype: torch.dtype,
        hub_cache_dir: str,
    ) -> tuple[CLIPModel, CLIPProcessor]:
        try:
            model = CLIPModel.from_pretrained(
                self.model_id,
                cache_dir=hub_cache_dir,
                local_files_only=local_files_only,
                dtype=dtype,
            )
        except TypeError:
            model = CLIPModel.from_pretrained(
                self.model_id,
                cache_dir=hub_cache_dir,
                local_files_only=local_files_only,
                torch_dtype=dtype,
            )

        processor = CLIPProcessor.from_pretrained(
            self.model_id,
            cache_dir=hub_cache_dir,
            local_files_only=local_files_only,
        )
        return model, processor

    def load(self) -> None:
        """Ładuje model i procesor CLIP, preferując lokalny cache offline."""
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        hub_cache_dir = _resolve_hub_cache_dir(self.cache_dir)

        try:
            model, processor = self._load_pretrained(
                local_files_only=True,
                dtype=dtype,
                hub_cache_dir=hub_cache_dir,
            )
        except OSError:
            model, processor = self._load_pretrained(
                local_files_only=False,
                dtype=dtype,
                hub_cache_dir=hub_cache_dir,
            )

        self.model = model.to(self.device)
        self.model.eval()
        self.processor = processor

    def extract_inputs(self, inputs: dict[str, torch.Tensor]) -> np.ndarray:
        """Ekstrahuje surowe cechy CLIP (B, 512) typu np.float32 z gotowych tensorów."""
        if self.model is None:
            self.load()
        assert self.model is not None

        non_blocking = self.device == "cuda"
        device_inputs = {
            k: v.to(self.device, non_blocking=non_blocking) for k, v in inputs.items()
        }
        autocast_ctx = (
            torch.amp.autocast("cuda") if self.device == "cuda" else nullcontext()
        )

        with torch.no_grad(), autocast_ctx:
            outputs = self.model.get_image_features(**device_inputs)
            features = (
                outputs if isinstance(outputs, torch.Tensor) else outputs.pooler_output
            )

        return np.asarray(
            features.to(torch.float32).cpu().numpy(),
            dtype=np.float32,
        )

    def extract_pil(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Ekstrahuje surowe cechy CLIP (B, 512) typu np.float32 z obrazów PIL."""
        if not images:
            return np.empty((0, settings.EMBEDDING_DIM), dtype=np.float32)

        if self.model is None or self.processor is None:
            self.load()
        assert self.processor is not None

        rgb_images = [img.convert("RGB") for img in images]
        inputs = self.processor(images=rgb_images, return_tensors="pt")
        return self.extract_inputs(dict(inputs))

"""Maps a validated request to Hunyuan3D-2 model variants.

Quality/multiview -> (HF repo, subfolder, inference steps). Turbo variants are
step-distilled, hence the low step counts. There is no mini multi-view variant,
so fast multi-view runs the standard MV checkpoint with reduced steps (the
frontend notes this is slower than single-image fast).
"""
from __future__ import annotations

from dataclasses import dataclass

from validation import GenerationRequest


@dataclass(frozen=True)
class ModelConfig:
    shape_repo: str
    shape_subfolder: str
    steps: int
    paint_repo: str | None
    paint_subfolder: str | None


_SHAPE = {
    ("fast", False): ("tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo", 5),
    ("high", False): ("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0", 30),
    ("fast", True): ("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo", 8),
    ("high", True): ("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv", 30),
}

_PAINT = {
    "fast": ("tencent/Hunyuan3D-2", "hunyuan3d-paint-v2-0-turbo"),
    "high": ("tencent/Hunyuan3D-2", "hunyuan3d-paint-v2-0"),
}


def model_config(req: GenerationRequest) -> ModelConfig:
    shape_repo, shape_subfolder, steps = _SHAPE[(req.quality, req.multiview)]
    paint_repo, paint_subfolder = _PAINT[req.quality]
    return ModelConfig(
        shape_repo=shape_repo,
        shape_subfolder=shape_subfolder,
        steps=steps,
        paint_repo=paint_repo,
        paint_subfolder=paint_subfolder,
    )

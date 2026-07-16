"""GPU-side Hunyuan3D-2 pipeline. Heavy deps import lazily; runs in Modal GPU containers."""
from __future__ import annotations

import io
from typing import Callable


def run_generation(
    images: dict[str, bytes],
    out_path: str,
    set_stage: Callable[[str], None],
    shape_repo: str,
    shape_subfolder: str,
    steps: int,
    paint_repo: str | None,
    paint_subfolder: str | None,
) -> None:
    import torch
    from PIL import Image
    from hy3dgen.rembg import BackgroundRemover
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    set_stage("preprocessing")
    remover = BackgroundRemover()
    pil = {
        view: remover(Image.open(io.BytesIO(data)).convert("RGB"))
        for view, data in images.items()
    }

    set_stage("generating shape")
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        shape_repo, subfolder=shape_subfolder
    )
    # Single image -> PIL image; multi-view -> dict of view tag -> PIL image.
    image_arg = pil["front"] if len(pil) == 1 else pil
    mesh = pipeline(
        image=image_arg,
        num_inference_steps=steps,
        generator=torch.manual_seed(2025),
    )[0]

    if paint_repo is not None:
        set_stage("painting texture")
        from hy3dgen.texgen import Hunyuan3DPaintPipeline

        paint = Hunyuan3DPaintPipeline.from_pretrained(
            paint_repo, subfolder=paint_subfolder
        )
        mesh = paint(mesh, image=pil["front"])

    set_stage("exporting")
    mesh.export(out_path)

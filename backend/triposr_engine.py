"""TripoSR inference engine. Heavy deps import lazily; safe to import anywhere."""
from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Callable

VENDOR_DIR = Path(__file__).resolve().parent / "vendor" / "TripoSR"

MC_RESOLUTION = {"fast": 128, "high": 256}

_model = None
_rembg_session = None


def _vendor_path() -> None:
    p = str(VENDOR_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    _install_mcubes_shim()


def _install_mcubes_shim() -> None:
    """TripoSR imports torchmcubes, whose build needs the CUDA toolkit. PyMCubes
    ships wheels and covers the one call TripoSR makes, so serve it under the
    torchmcubes module name when the real package isn't installed."""
    if "torchmcubes" in sys.modules:
        return
    try:
        import torchmcubes  # noqa: F401 — real package, if the user built it
        return
    except ImportError:
        pass
    import types

    import mcubes
    import numpy as np
    import torch

    def marching_cubes(level, threshold):
        verts, tris = mcubes.marching_cubes(level.detach().cpu().numpy(), threshold)
        # TripoSR's helper flips vertex axes [2,1,0] after this call to undo
        # torchmcubes' zyx output; PyMCubes already returns index order, so
        # pre-flip here to cancel that out.
        verts = verts[:, [2, 1, 0]]
        return (
            torch.from_numpy(verts.astype(np.float32)),
            torch.from_numpy(tris.astype(np.int64)),
        )

    shim = types.ModuleType("torchmcubes")
    shim.marching_cubes = marching_cubes
    sys.modules["torchmcubes"] = shim


def _load_model():
    global _model
    if _model is None:
        _vendor_path()
        import torch
        from tsr.system import TSR

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = TSR.from_pretrained(
            "stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt"
        )
        model.renderer.set_chunk_size(8192)
        model.to(device)
        _model = (model, device)
    return _model


def run_generation(
    image_bytes: bytes, quality: str, out_path: str, set_stage: Callable[[str], None]
) -> None:
    import numpy as np
    import rembg
    from PIL import Image

    _vendor_path()
    from tsr.utils import remove_background, resize_foreground

    global _rembg_session

    set_stage("preprocessing")
    if _rembg_session is None:
        _rembg_session = rembg.new_session()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = remove_background(image, _rembg_session)
    image = resize_foreground(image, 0.85)
    arr = np.array(image).astype(np.float32) / 255.0
    arr = arr[:, :, :3] * arr[:, :, 3:4] + (1 - arr[:, :, 3:4]) * 0.5
    image = Image.fromarray((arr * 255.0).astype(np.uint8))

    set_stage("generating shape")
    import torch

    model, device = _load_model()
    with torch.no_grad():
        scene_codes = model([image], device=device)
    mesh = model.extract_mesh(scene_codes, True, resolution=MC_RESOLUTION[quality])[0]

    set_stage("exporting")
    mesh.export(out_path)

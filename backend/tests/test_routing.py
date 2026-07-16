from dataclasses import asdict

from routing import model_config
from validation import ImageInput, validate_request


def req(n: int, quality: str):
    views = ["front", "back", "left", "right"][:n]
    images = [
        ImageInput(filename=f"{v}.png", content_type="image/png", size=1024, view=v if n > 1 else None)
        for v in views
    ]
    return validate_request(images, quality)


def test_fast_single_uses_mini_turbo():
    cfg = model_config(req(1, "fast"))
    assert cfg.shape_repo == "tencent/Hunyuan3D-2mini"
    assert cfg.shape_subfolder == "hunyuan3d-dit-v2-mini-turbo"
    assert cfg.steps == 5
    assert cfg.paint_subfolder == "hunyuan3d-paint-v2-0-turbo"


def test_high_single_uses_full_model():
    cfg = model_config(req(1, "high"))
    assert cfg.shape_repo == "tencent/Hunyuan3D-2"
    assert cfg.shape_subfolder == "hunyuan3d-dit-v2-0"
    assert cfg.steps == 30
    assert cfg.paint_subfolder == "hunyuan3d-paint-v2-0"


def test_fast_multiview_uses_mv_turbo():
    cfg = model_config(req(2, "fast"))
    assert cfg.shape_repo == "tencent/Hunyuan3D-2mv"
    assert cfg.shape_subfolder == "hunyuan3d-dit-v2-mv-turbo"
    assert cfg.steps == 8


def test_high_multiview_uses_mv():
    cfg = model_config(req(3, "high"))
    assert cfg.shape_repo == "tencent/Hunyuan3D-2mv"
    assert cfg.shape_subfolder == "hunyuan3d-dit-v2-mv"
    assert cfg.steps == 30


def test_config_keys_match_run_generation_kwargs():
    keys = set(asdict(model_config(req(1, "fast"))))
    assert keys == {"shape_repo", "shape_subfolder", "steps", "paint_repo", "paint_subfolder"}

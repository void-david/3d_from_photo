# Photo-to-3D Ecommerce Demo Implementation Plan

> **SUPERSEDED (2026-07-16):** the cloud-GPU backend this plan built (Tasks 3-5)
> was replaced the same day by a local inference server — see
> `2026-07-16-local-inference-pivot.md`. Frontend tasks (6-12) remain accurate.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A React demo app that turns product photos into interactive 3D assets via a self-hosted Hunyuan3D-2 pipeline on Modal serverless GPUs.

**Architecture:** Two-tier. A Vite + React + TypeScript frontend (upload, fast/high quality toggle, polling progress, `<model-viewer>` viewer, mock product page) talks HTTP to a single Modal Python app that bundles FastAPI endpoints, GPU generation functions, and a Modal Volume for GLB storage. No other servers.

**Tech Stack:** React 19, Vite, TypeScript, Vitest, @testing-library/react, @google/model-viewer, Python 3.11 (in Modal containers), Modal, FastAPI, Hunyuan3D-2 (`hy3dgen`), pytest.

**Spec:** `docs/superpowers/specs/2026-07-16-photo-to-3d-demo-design.md`

## Global Constraints

- API paths (exact): `POST /generate`, `GET /status/{job_id}`, `GET /model/{job_id}.glb`.
- Quality values (exact strings): `"fast"` | `"high"`. View tags: `"front"` | `"back"` | `"left"` | `"right"`.
- Limits: 1–4 images per request, ≤10MB each, types `image/jpeg` / `image/png` / `image/webp`. Multi-view (2+ images) requires unique view tags including `front`.
- Stage strings (exact, backend emits / frontend maps): `queued`, `preprocessing`, `generating shape`, `painting texture`, `exporting`, `done`.
- Status response shape: `{"state": "running"|"done"|"error", "stage": str|null, "detail": str|null}`. Submit response: `{"job_id": "<fc-...>"}`.
- Env vars (exact names): `VITE_API_BASE_URL`, `VITE_MOCK_API` (frontend); `ALLOWED_ORIGINS` (backend, comma-separated).
- Modal names (exact): app `photo-to-3d`, volume `photo-to-3d-outputs`, dict `photo-to-3d-stages`.
- **USER GATE (from spec):** any external-service signup, credential, or interactive login (Modal account, `modal token new`) requires asking the user for approval first; the user runs interactive logins themselves. Never create accounts or tokens unilaterally.
- All shell commands run from repo root `/home/david/Documents/3d_from_photo` unless a `cd` is shown.
- TDD everywhere a test can run locally; commit at the end of every task.

## File Structure

```
backend/
  requirements-dev.txt      # local dev/test deps (modal, fastapi, pytest, pillow)
  validation.py             # pure request validation -> GenerationRequest
  routing.py                # (quality, multiview) -> ModelConfig
  generation.py             # GPU-side Hunyuan3D-2 pipeline (imports heavy libs lazily)
  modal_app.py              # Modal app: images, GPU functions, FastAPI endpoints
  tests/test_validation.py
  tests/test_routing.py
  tests/test_api.py
  DEPLOYMENT.md             # written at deploy time: URL, smoke-test results
frontend/                   # Vite react-ts scaffold plus:
  src/types.ts
  src/api/client.ts         # ApiClient interface + HTTP impl + createClient()
  src/api/mock.ts           # simulated client for VITE_MOCK_API=1
  src/hooks/useGeneration.ts
  src/components/UploadPanel.tsx
  src/components/GenerationProgress.tsx
  src/components/ViewerPanel.tsx
  src/components/ProductPageMock.tsx
  src/model-viewer.d.ts
  src/test-setup.ts
  public/mock/sample.glb    # bundled sample asset for mock mode
```

---

### Task 1: Backend scaffold + request validation

**Files:**
- Create: `.gitignore`, `backend/requirements-dev.txt`, `backend/validation.py`
- Test: `backend/tests/test_validation.py`

**Interfaces:**
- Produces: `ImageInput(filename, content_type, size, view=None)` frozen dataclass; `GenerationRequest(quality, images)` with `.multiview` property; `ValidationError(code, message)` (subclass of `ValueError` with `.code`/`.message`); `validate_request(images: list[ImageInput], quality: str) -> GenerationRequest`.

- [ ] **Step 1: Create scaffolding**

`.gitignore`:

```
node_modules/
dist/
.venv/
__pycache__/
.pytest_cache/
.env.local
```

`backend/requirements-dev.txt`:

```
modal>=1.0
fastapi[standard]>=0.115
httpx>=0.27
pytest>=8
pillow>=10
```

Run: `python3 -m venv backend/.venv && backend/.venv/bin/pip install -r backend/requirements-dev.txt`
Expected: installs succeed (this venv is dev/test only; GPU deps never install locally).

- [ ] **Step 2: Write the failing tests**

`backend/tests/test_validation.py`:

```python
import pytest

from validation import ImageInput, ValidationError, validate_request


def img(**kw):
    base = dict(filename="a.png", content_type="image/png", size=1024, view=None)
    base.update(kw)
    return ImageInput(**base)


class TestSingleImage:
    def test_valid_single_image(self):
        req = validate_request([img()], "fast")
        assert req.quality == "fast"
        assert req.multiview is False

    def test_rejects_bad_quality(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img()], "ultra")
        assert e.value.code == "bad_quality"

    def test_rejects_zero_images(self):
        with pytest.raises(ValidationError) as e:
            validate_request([], "fast")
        assert e.value.code == "bad_image_count"

    def test_rejects_unsupported_type(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img(content_type="application/pdf")], "fast")
        assert e.value.code == "bad_type"

    def test_rejects_oversized_file(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img(size=11 * 1024 * 1024)], "fast")
        assert e.value.code == "too_large"

    def test_rejects_empty_file(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img(size=0)], "fast")
        assert e.value.code == "empty_file"


class TestMultiView:
    def test_valid_multiview(self):
        req = validate_request([img(view="front"), img(view="back")], "high")
        assert req.multiview is True

    def test_requires_view_tags(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img(), img()], "fast")
        assert e.value.code == "bad_view"

    def test_rejects_duplicate_views(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img(view="front"), img(view="front")], "fast")
        assert e.value.code == "duplicate_view"

    def test_requires_front_view(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img(view="left"), img(view="back")], "fast")
        assert e.value.code == "missing_front"

    def test_rejects_five_images(self):
        views = ["front", "back", "left", "right"]
        images = [img(view=v) for v in views] + [img(view="front")]
        with pytest.raises(ValidationError) as e:
            validate_request(images, "fast")
        assert e.value.code == "bad_image_count"
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd backend && .venv/bin/pytest tests/test_validation.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'validation'`. (pytest's rootdir insertion makes `backend/` importable when run from `backend/`.)

- [ ] **Step 4: Write the implementation**

`backend/validation.py`:

```python
"""Pure request validation — no Modal or FastAPI imports, unit-testable anywhere."""
from __future__ import annotations

from dataclasses import dataclass

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGES = 4
VIEW_TAGS = ("front", "back", "left", "right")
QUALITIES = ("fast", "high")


class ValidationError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ImageInput:
    filename: str
    content_type: str
    size: int
    view: str | None = None


@dataclass(frozen=True)
class GenerationRequest:
    quality: str
    images: tuple[ImageInput, ...]

    @property
    def multiview(self) -> bool:
        return len(self.images) > 1


def validate_request(images: list[ImageInput], quality: str) -> GenerationRequest:
    if quality not in QUALITIES:
        raise ValidationError("bad_quality", f"quality must be one of {'/'.join(QUALITIES)}")
    if not 1 <= len(images) <= MAX_IMAGES:
        raise ValidationError("bad_image_count", f"provide between 1 and {MAX_IMAGES} images")
    for img in images:
        if img.content_type not in ALLOWED_CONTENT_TYPES:
            raise ValidationError("bad_type", f"{img.filename}: unsupported type {img.content_type}")
        if img.size > MAX_IMAGE_BYTES:
            raise ValidationError("too_large", f"{img.filename}: exceeds the 10MB limit")
        if img.size == 0:
            raise ValidationError("empty_file", f"{img.filename}: file is empty")
    if len(images) > 1:
        views = [img.view for img in images]
        if any(v not in VIEW_TAGS for v in views):
            raise ValidationError("bad_view", "each image needs a view tag: front, back, left, or right")
        if len(set(views)) != len(views):
            raise ValidationError("duplicate_view", "view tags must be unique")
        if "front" not in views:
            raise ValidationError("missing_front", "multi-view requires a front image")
    return GenerationRequest(quality=quality, images=tuple(images))
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd backend && .venv/bin/pytest tests/test_validation.py -v`
Expected: 11 passed.

- [ ] **Step 6: Commit**

```bash
git add .gitignore backend/requirements-dev.txt backend/validation.py backend/tests/test_validation.py
git commit -m "feat(backend): request validation for image count, type, size, and view tags"
```

---

### Task 2: Model routing config

**Files:**
- Create: `backend/routing.py`
- Test: `backend/tests/test_routing.py`

**Interfaces:**
- Consumes: `GenerationRequest` from `validation.py`.
- Produces: `ModelConfig(shape_repo, shape_subfolder, steps, paint_repo, paint_subfolder)` frozen dataclass; `model_config(req: GenerationRequest) -> ModelConfig`. `dataclasses.asdict(cfg)` keys must exactly match `run_generation`'s model kwargs (Task 3). GPU sizing note: fast→A10G, high→L40S is encoded in Task 4's function decorators, not here.

- [ ] **Step 1: Write the failing tests**

`backend/tests/test_routing.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd backend && .venv/bin/pytest tests/test_routing.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'routing'`.

- [ ] **Step 3: Write the implementation**

`backend/routing.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd backend && .venv/bin/pytest tests/test_routing.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/routing.py backend/tests/test_routing.py
git commit -m "feat(backend): route quality/multiview to Hunyuan3D-2 model variants"
```

---

### Task 3: GPU generation module

**Files:**
- Create: `backend/generation.py`

**Interfaces:**
- Produces: `run_generation(images: dict[str, bytes], out_path: str, set_stage: Callable[[str], None], shape_repo: str, shape_subfolder: str, steps: int, paint_repo: str | None, paint_subfolder: str | None) -> None`. `images` keys are view tags (single-image requests arrive as `{"front": bytes}`). Emits stages `preprocessing`, `generating shape`, `painting texture`, `exporting` via `set_stage`. Writes a GLB to `out_path`.
- Note: heavy imports (`torch`, `hy3dgen`, `PIL`) live *inside* the function so the module imports cleanly anywhere; this file only runs for real inside Modal GPU containers.

- [ ] **Step 1: Write the module**

`backend/generation.py`:

```python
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
```

- [ ] **Step 2: Verify the module imports cleanly without GPU deps**

Run: `cd backend && .venv/bin/python -c "import generation; print('ok')"`
Expected: `ok` (proves no heavy imports at module level — required for the web container to import `modal_app` later).

API-drift note for the implementer: the `hy3dgen` calls above match the Hunyuan3D-2 repo as of early 2026. The deploy smoke test (Task 5) is the checkpoint that catches drift; if it fails inside the pipeline, compare against `/opt/hunyuan3d/README.md` and `minimal_demo.py` in the cloned repo and adjust only this file — the signature consumed by `modal_app.py` must not change.

- [ ] **Step 3: Commit**

```bash
git add backend/generation.py
git commit -m "feat(backend): Hunyuan3D-2 generation pipeline with staged progress"
```

---

### Task 4: Modal app — images, GPU functions, FastAPI endpoints

**Files:**
- Create: `backend/modal_app.py`
- Test: `backend/tests/test_api.py`

**Interfaces:**
- Consumes: `validate_request`/`ImageInput`/`ValidationError` (Task 1), `model_config` (Task 2), `run_generation` (Task 3, lazily).
- Produces: module-level `web_app` (FastAPI), `GPU_FUNCTIONS: dict[str, ...]` keyed `"fast"`/`"high"` (each `.spawn(images: dict[str, bytes], cfg: dict)`), `stages` (dict-like), `volume`, `OUTPUTS_DIR`, `FunctionCall` — all looked up at call time inside handlers so tests can monkeypatch them. Deployed endpoint names: ASGI function `api`.

- [ ] **Step 1: Write the failing tests**

`backend/tests/test_api.py`:

```python
import io

import pytest
from fastapi.testclient import TestClient

import modal_app


class FakeCall:
    object_id = "fc-abc123"


class FakeFn:
    def __init__(self):
        self.spawned = []

    def spawn(self, images, cfg):
        self.spawned.append((images, cfg))
        return FakeCall()


@pytest.fixture
def fake_fn(monkeypatch):
    fn = FakeFn()
    monkeypatch.setitem(modal_app.GPU_FUNCTIONS, "fast", fn)
    monkeypatch.setitem(modal_app.GPU_FUNCTIONS, "high", fn)
    return fn


@pytest.fixture
def client(fake_fn):
    return TestClient(modal_app.web_app)


def png(name="ring.png"):
    return ("images", (name, io.BytesIO(b"\x89PNG-fake-bytes"), "image/png"))


def test_generate_returns_job_id(client, fake_fn):
    resp = client.post("/generate", files=[png()], data={"quality": "fast"})
    assert resp.status_code == 200
    assert resp.json() == {"job_id": "fc-abc123"}
    images, cfg = fake_fn.spawned[0]
    assert set(images) == {"front"}
    assert cfg["shape_repo"] == "tencent/Hunyuan3D-2mini"


def test_generate_rejects_bad_type(client):
    resp = client.post(
        "/generate",
        files=[("images", ("doc.pdf", io.BytesIO(b"%PDF"), "application/pdf"))],
        data={"quality": "fast"},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "bad_type"


def test_generate_multiview_needs_views(client):
    resp = client.post(
        "/generate", files=[png("a.png"), png("b.png")], data={"quality": "high"}
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "bad_view"


def test_generate_multiview_routes_views(client, fake_fn):
    resp = client.post(
        "/generate",
        files=[png("front.png"), png("back.png")],
        data={"quality": "high", "views": ["front", "back"]},
    )
    assert resp.status_code == 200
    images, cfg = fake_fn.spawned[0]
    assert set(images) == {"front", "back"}
    assert cfg["shape_repo"] == "tencent/Hunyuan3D-2mv"


class FakeStatusCall:
    def __init__(self, outcome):
        self.outcome = outcome

    def get(self, timeout):
        if self.outcome == "pending":
            raise TimeoutError()
        if self.outcome == "failed":
            raise RuntimeError("CUDA out of memory")
        return {"glb": "fc-abc123.glb"}


@pytest.fixture
def fake_status(monkeypatch):
    def install(outcome):
        class FakeFC:
            @staticmethod
            def from_id(job_id):
                return FakeStatusCall(outcome)

        monkeypatch.setattr(modal_app, "FunctionCall", FakeFC)

    return install


def test_status_running_reports_stage(client, fake_status, monkeypatch):
    fake_status("pending")
    monkeypatch.setattr(modal_app, "stages", {"fc-abc123": "generating shape"})
    resp = client.get("/status/fc-abc123")
    assert resp.json() == {"state": "running", "stage": "generating shape", "detail": None}


def test_status_pending_without_stage_reports_queued(client, fake_status, monkeypatch):
    fake_status("pending")
    monkeypatch.setattr(modal_app, "stages", {})
    assert client.get("/status/fc-abc123").json()["stage"] == "queued"


def test_status_done(client, fake_status):
    fake_status("done")
    body = client.get("/status/fc-abc123").json()
    assert body["state"] == "done"


def test_status_error_surfaces_detail(client, fake_status):
    fake_status("failed")
    body = client.get("/status/fc-abc123").json()
    assert body["state"] == "error"
    assert "CUDA out of memory" in body["detail"]


def test_status_rejects_malformed_job_id(client):
    assert client.get("/status/notajob").status_code == 404


class FakeVolume:
    def reload(self):
        pass


def test_model_serves_glb(client, tmp_path, monkeypatch):
    monkeypatch.setattr(modal_app, "OUTPUTS_DIR", str(tmp_path))
    monkeypatch.setattr(modal_app, "volume", FakeVolume())
    (tmp_path / "fc-abc123.glb").write_bytes(b"glTF-fake-binary")
    resp = client.get("/model/fc-abc123.glb")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "model/gltf-binary"
    assert resp.content == b"glTF-fake-binary"


def test_model_missing_returns_404(client, tmp_path, monkeypatch):
    monkeypatch.setattr(modal_app, "OUTPUTS_DIR", str(tmp_path))
    monkeypatch.setattr(modal_app, "volume", FakeVolume())
    assert client.get("/model/fc-abc123.glb").status_code == 404
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd backend && .venv/bin/pytest tests/test_api.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'modal_app'`.

- [ ] **Step 3: Write the implementation**

`backend/modal_app.py`:

```python
"""Modal app: FastAPI endpoints + Hunyuan3D-2 GPU functions in one deployable unit."""
from __future__ import annotations

import os
import re
from dataclasses import asdict
from pathlib import Path

import modal
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from modal import FunctionCall

from routing import model_config
from validation import ImageInput, ValidationError, validate_request

app = modal.App("photo-to-3d")

OUTPUTS_DIR = "/outputs"
volume = modal.Volume.from_name("photo-to-3d-outputs", create_if_missing=True)
stages = modal.Dict.from_name("photo-to-3d-stages", create_if_missing=True)

HUNYUAN_REPOS = (
    "tencent/Hunyuan3D-2",
    "tencent/Hunyuan3D-2mini",
    "tencent/Hunyuan3D-2mv",
)


def download_weights() -> None:
    from huggingface_hub import snapshot_download

    for repo in HUNYUAN_REPOS:
        snapshot_download(repo)


CUDA_ARCHES = "8.0;8.6;8.9;9.0"

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0", "libgomp1", "libegl1")
    .pip_install("torch==2.5.1", "torchvision==0.20.1")
    .pip_install("huggingface_hub[hf_transfer]", "fastapi[standard]")
    .run_commands(
        "git clone --depth 1 https://github.com/Tencent/Hunyuan3D-2 /opt/hunyuan3d",
        "pip install -r /opt/hunyuan3d/requirements.txt",
        "pip install -e /opt/hunyuan3d",
        f"cd /opt/hunyuan3d/hy3dgen/texgen/custom_rasterizer"
        f" && TORCH_CUDA_ARCH_LIST='{CUDA_ARCHES}' pip install --no-build-isolation .",
        f"cd /opt/hunyuan3d/hy3dgen/texgen/differentiable_renderer"
        f" && TORCH_CUDA_ARCH_LIST='{CUDA_ARCHES}' pip install --no-build-isolation .",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .run_function(download_weights, timeout=3600)
    .add_local_python_source("generation", "routing", "validation")
)

web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi[standard]")
    .add_local_python_source("routing", "validation")
)

GPU_TIMEOUT = 900  # generous: covers cold model load + high-quality texture pass


def _run_job(images: dict[str, bytes], cfg: dict) -> dict:
    from generation import run_generation

    job_id = modal.current_function_call_id()

    def set_stage(stage: str) -> None:
        stages[job_id] = stage

    run_generation(
        images=images,
        out_path=f"{OUTPUTS_DIR}/{job_id}.glb",
        set_stage=set_stage,
        **cfg,
    )
    volume.commit()
    return {"glb": f"{job_id}.glb"}


@app.function(image=gpu_image, gpu="A10G", volumes={OUTPUTS_DIR: volume}, timeout=GPU_TIMEOUT)
def generate_fast(images: dict, cfg: dict) -> dict:
    return _run_job(images, cfg)


@app.function(image=gpu_image, gpu="L40S", volumes={OUTPUTS_DIR: volume}, timeout=GPU_TIMEOUT)
def generate_high(images: dict, cfg: dict) -> dict:
    return _run_job(images, cfg)


GPU_FUNCTIONS = {"fast": generate_fast, "high": generate_high}

JOB_ID_RE = re.compile(r"^fc-[A-Za-z0-9]+$")

web_app = FastAPI(title="photo-to-3d")
web_app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get(
        "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


@web_app.post("/generate")
async def generate(
    images: list[UploadFile] = File(...),
    quality: str = Form("fast"),
    views: list[str] | None = Form(None),
):
    blobs = [await f.read() for f in images]
    inputs = []
    for i, (f, blob) in enumerate(zip(images, blobs)):
        view = views[i] if views is not None and i < len(views) else None
        inputs.append(
            ImageInput(
                filename=f.filename or f"image-{i}",
                content_type=f.content_type or "",
                size=len(blob),
                view=view,
            )
        )
    try:
        req = validate_request(inputs, quality)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail={"code": e.code, "message": e.message})
    cfg = model_config(req)
    payload = {img.view or "front": blob for img, blob in zip(req.images, blobs)}
    call = GPU_FUNCTIONS[req.quality].spawn(payload, asdict(cfg))
    return {"job_id": call.object_id}


@web_app.get("/status/{job_id}")
def status(job_id: str):
    if not JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=404, detail="unknown job")
    try:
        FunctionCall.from_id(job_id).get(timeout=0)
        return {"state": "done", "stage": "done", "detail": None}
    except TimeoutError:
        return {"state": "running", "stage": stages.get(job_id, "queued"), "detail": None}
    except Exception as e:  # remote failure or unknown id
        return {"state": "error", "stage": "failed", "detail": str(e)[:500]}


@web_app.get("/model/{job_id}.glb")
def model_file(job_id: str):
    if not JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=404, detail="unknown job")
    volume.reload()
    path = Path(OUTPUTS_DIR) / f"{job_id}.glb"
    if not path.exists():
        raise HTTPException(status_code=404, detail="model not ready")
    return Response(content=path.read_bytes(), media_type="model/gltf-binary")


@app.function(image=web_image, volumes={OUTPUTS_DIR: volume})
@modal.asgi_app()
def api():
    return web_app
```

Notes for the implementer: `fastapi` is installed in the *GPU* image too because Modal imports this whole module inside GPU containers. `generation` is imported lazily inside `_run_job`, so the web container (whose image lacks `generation.py`... actually it lacks torch/hy3dgen) never touches it. Handlers reference `GPU_FUNCTIONS`, `stages`, `volume`, `OUTPUTS_DIR`, `FunctionCall` as module attributes at call time — that is what makes the tests' monkeypatching work; do not refactor them into closures or default args.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd backend && .venv/bin/pytest tests/ -v`
Expected: all tests pass (validation 11, routing 5, api 12). Importing `modal_app` locally is fine: Modal objects are lazy and need no auth until deploy.

- [ ] **Step 5: Commit**

```bash
git add backend/modal_app.py backend/tests/test_api.py
git commit -m "feat(backend): Modal app with FastAPI endpoints and GPU generation functions"
```

---

### Task 5: Modal account setup, deploy, and smoke test — **USER GATE**

**Files:**
- Create: `backend/DEPLOYMENT.md`

**Interfaces:**
- Consumes: the complete backend (Tasks 1–4).
- Produces: a live API base URL `https://<workspace>--photo-to-3d-api.modal.run`, recorded in `backend/DEPLOYMENT.md`. Task 13 reads it from there.

- [ ] **Step 1: Ask the user for approval (STOP — do not proceed without it)**

Per the spec's tooling section: ask the user, in chat, for approval to (a) use/create a Modal account and (b) authenticate the CLI. Explain: Modal hosts the GPU functions; the free tier includes ~$30/mo of credits; authentication opens a browser. Wait for explicit approval.

- [ ] **Step 2: User runs the interactive login themselves**

Ask the user to run (the `!` prefix runs it in-session so output lands in the conversation):

```
! backend/.venv/bin/modal token new
```

This opens a browser to create/log into their Modal account and writes `~/.modal.toml`.

- [ ] **Step 3: Verify authentication**

Run: `backend/.venv/bin/modal profile current`
Expected: prints the user's workspace name (no auth error).

- [ ] **Step 4: Deploy**

Run: `cd backend && .venv/bin/modal deploy modal_app.py` (use a 600000ms timeout and `run_in_background` — the first build clones Hunyuan3D-2, compiles the CUDA rasterizer, and bakes ~30GB of weights into the image; expect 30–90 minutes. Subsequent deploys reuse the cached image and take seconds.)
Expected final output: `✓ Created web function api => https://<workspace>--photo-to-3d-api.modal.run`

If the image build fails (most likely in the `custom_rasterizer` compile or `hy3dgen` install), use superpowers:systematic-debugging; typical fixes are pinning a Hunyuan3D-2 commit or adjusting apt packages — keep fixes inside `gpu_image` in `modal_app.py`.

- [ ] **Step 5: Smoke test — fast, single image**

Create a synthetic product photo and run one real generation end to end:

```bash
backend/.venv/bin/python - <<'EOF'
from PIL import Image, ImageDraw
img = Image.new("RGB", (512, 512), "white")
d = ImageDraw.Draw(img)
d.ellipse((156, 156, 356, 356), fill=(180, 40, 40), outline=(40, 10, 10), width=6)
img.save("/tmp/claude-smoke.png")
EOF
URL="https://<workspace>--photo-to-3d-api.modal.run"   # from Step 4
JOB=$(curl -s -F "images=@/tmp/claude-smoke.png;type=image/png" -F quality=fast "$URL/generate" \
  | backend/.venv/bin/python -c "import sys,json;print(json.load(sys.stdin)['job_id'])")
echo "job: $JOB"
for i in $(seq 1 120); do
  STATE=$(curl -s "$URL/status/$JOB")
  echo "$STATE"
  echo "$STATE" | grep -q '"done"\|"error"' && break
  sleep 5
done
curl -s -o /tmp/claude-smoke-out.glb "$URL/model/$JOB.glb"
head -c 4 /tmp/claude-smoke-out.glb; echo
```

Expected: status progresses through `queued` → `preprocessing` → `generating shape` → `painting texture` → `exporting` → done; final line prints `glTF`. First run includes a cold start (~1–2 min extra).

- [ ] **Step 6: Smoke test — high quality**

Repeat Step 5 with `-F quality=high`. Expected: same progression, longer runtime (~2–4 min warm), `glTF` magic bytes at the end. If either variant OOMs, bump that function's `gpu=` one tier (A10G→L40S, L40S→A100-40GB) in `modal_app.py`, redeploy, and note it in DEPLOYMENT.md.

- [ ] **Step 7: Record and commit**

`backend/DEPLOYMENT.md`:

```markdown
# Deployment

- API base URL: https://<workspace>--photo-to-3d-api.modal.run  (fill in actual)
- Deployed: 2026-MM-DD via `modal deploy modal_app.py` from `backend/`
- Smoke tests: fast=PASS/FAIL (<duration>), high=PASS/FAIL (<duration>)
- Redeploy after backend changes: `cd backend && .venv/bin/modal deploy modal_app.py`
- Frontend env: set `VITE_API_BASE_URL` to the URL above in `frontend/.env.local`
```

```bash
git add backend/DEPLOYMENT.md
git commit -m "docs(backend): record Modal deployment URL and smoke-test results"
```

---

### Task 6: Frontend scaffold, types, and HTTP client

**Files:**
- Create: `frontend/` (Vite react-ts scaffold), `frontend/vitest.config.ts`, `frontend/src/test-setup.ts`, `frontend/src/types.ts`, `frontend/src/api/client.ts`
- Modify: `frontend/package.json` (test script), `frontend/src/vite-env.d.ts`
- Test: `frontend/src/api/client.test.ts`

**Interfaces:**
- Produces: types `Quality`, `ViewTag`, `JobState`, `StatusResponse`; `ApiClient` interface `{ submit(files, quality, views?) => Promise<string>; status(jobId) => Promise<StatusResponse>; modelUrl(jobId) => string }`; `ApiError`; `createHttpClient(baseUrl)`; `createClient()` (mock-aware factory — mock branch lands in Task 7 and is stubbed `TODO`-free here by importing lazily then).

- [ ] **Step 1: Scaffold**

```bash
npm create vite@latest frontend -- --template react-ts
cd frontend && npm install
npm install @google/model-viewer
npm install -D vitest jsdom @testing-library/react @testing-library/jest-dom @testing-library/user-event
```

In `frontend/package.json` scripts, add: `"test": "vitest run"`.

`frontend/vitest.config.ts`:

```ts
import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    setupFiles: "./src/test-setup.ts",
  },
});
```

`frontend/src/test-setup.ts`:

```ts
import "@testing-library/jest-dom/vitest";

// jsdom lacks object URLs; UploadPanel uses them for thumbnails.
let objectUrlCounter = 0;
if (!URL.createObjectURL) {
  URL.createObjectURL = () => `blob:mock-${objectUrlCounter++}`;
  URL.revokeObjectURL = () => {};
}
```

Append to `frontend/src/vite-env.d.ts`:

```ts
interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string;
  readonly VITE_MOCK_API?: string;
}
```

- [ ] **Step 2: Write types**

`frontend/src/types.ts`:

```ts
export type Quality = "fast" | "high";
export type ViewTag = "front" | "back" | "left" | "right";
export type JobState = "running" | "done" | "error";

export interface StatusResponse {
  state: JobState;
  stage?: string | null;
  detail?: string | null;
}
```

- [ ] **Step 3: Write the failing tests**

`frontend/src/api/client.test.ts`:

```ts
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, createHttpClient } from "./client";

const fetchMock = vi.fn();
vi.stubGlobal("fetch", fetchMock);

afterEach(() => fetchMock.mockReset());

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const client = createHttpClient("http://api.test");
const file = new File(["x"], "ring.png", { type: "image/png" });

describe("createHttpClient", () => {
  it("submits images and returns the job id", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ job_id: "fc-1" }));
    const jobId = await client.submit([file], "fast");
    expect(jobId).toBe("fc-1");
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("http://api.test/generate");
    const form = init.body as FormData;
    expect(form.getAll("images")).toHaveLength(1);
    expect(form.get("quality")).toBe("fast");
    expect(form.getAll("views")).toHaveLength(0);
  });

  it("appends view tags in image order", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ job_id: "fc-2" }));
    await client.submit([file, file], "high", ["front", "back"]);
    const form = fetchMock.mock.calls[0][1].body as FormData;
    expect(form.getAll("views")).toEqual(["front", "back"]);
    expect(form.get("quality")).toBe("high");
  });

  it("throws ApiError with the backend message on 422", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({ detail: { code: "bad_type", message: "unsupported type" } }, 422)
    );
    await expect(client.submit([file], "fast")).rejects.toThrow("unsupported type");
    await expect(
      client.submit([file], "fast").catch((e) => Promise.reject(e as ApiError))
    ).rejects.toBeInstanceOf(ApiError);
  });

  it("fetches status", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({ state: "running", stage: "generating shape", detail: null })
    );
    const s = await client.status("fc-1");
    expect(fetchMock.mock.calls[0][0]).toBe("http://api.test/status/fc-1");
    expect(s).toEqual({ state: "running", stage: "generating shape", detail: null });
  });

  it("builds the model url", () => {
    expect(client.modelUrl("fc-1")).toBe("http://api.test/model/fc-1.glb");
  });
});
```

- [ ] **Step 4: Run tests to verify they fail**

Run: `cd frontend && npm test`
Expected: FAIL — cannot resolve `./client`.

- [ ] **Step 5: Write the implementation**

`frontend/src/api/client.ts`:

```ts
import type { Quality, StatusResponse, ViewTag } from "../types";
import { createMockClient } from "./mock";

export interface ApiClient {
  submit(files: File[], quality: Quality, views?: ViewTag[]): Promise<string>;
  status(jobId: string): Promise<StatusResponse>;
  modelUrl(jobId: string): string;
}

export class ApiError extends Error {
  constructor(message: string, readonly code?: string) {
    super(message);
    this.name = "ApiError";
  }
}

export function createHttpClient(baseUrl: string): ApiClient {
  return {
    async submit(files, quality, views) {
      const form = new FormData();
      for (const f of files) form.append("images", f);
      form.append("quality", quality);
      for (const v of views ?? []) form.append("views", v);
      const res = await fetch(`${baseUrl}/generate`, { method: "POST", body: form });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        throw new ApiError(
          body?.detail?.message ?? `Request failed (${res.status})`,
          body?.detail?.code
        );
      }
      const data = await res.json();
      return data.job_id as string;
    },

    async status(jobId) {
      const res = await fetch(`${baseUrl}/status/${jobId}`);
      if (!res.ok) throw new ApiError(`Status check failed (${res.status})`);
      return (await res.json()) as StatusResponse;
    },

    modelUrl(jobId) {
      return `${baseUrl}/model/${jobId}.glb`;
    },
  };
}

export function createClient(): ApiClient {
  if (import.meta.env.VITE_MOCK_API === "1") return createMockClient();
  return createHttpClient(import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000");
}
```

Also create a placeholder `frontend/src/api/mock.ts` so the import resolves (Task 7 replaces it):

```ts
import type { ApiClient } from "./client";

export function createMockClient(): ApiClient {
  throw new Error("mock client not implemented yet (Task 7)");
}
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `cd frontend && npm test`
Expected: 5 passed.

- [ ] **Step 7: Commit**

```bash
git add frontend
git commit -m "feat(frontend): Vite scaffold, shared types, and HTTP API client"
```

---

### Task 7: Mock API client + bundled sample GLB

**Files:**
- Modify: `frontend/src/api/mock.ts` (replace placeholder)
- Create: `frontend/public/mock/sample.glb`
- Test: `frontend/src/api/mock.test.ts`

**Interfaces:**
- Consumes: `ApiClient`, `StatusResponse` types.
- Produces: `createMockClient(opts?: { msPerStage?: number }): ApiClient` — simulates stage progression over wall-clock time; `modelUrl()` always returns `/mock/sample.glb`.

- [ ] **Step 1: Download the sample asset**

```bash
mkdir -p frontend/public/mock
curl -sL -o frontend/public/mock/sample.glb \
  https://github.com/KhronosGroup/glTF-Sample-Assets/raw/main/Models/Duck/glTF-Binary/Duck.glb
head -c 4 frontend/public/mock/sample.glb; echo
```

Expected: prints `glTF`. (Khronos sample model, CC-BY — dev placeholder only.)

- [ ] **Step 2: Write the failing tests**

`frontend/src/api/mock.test.ts`:

```ts
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { createMockClient } from "./mock";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

it("progresses through stages to done", async () => {
  const client = createMockClient({ msPerStage: 1000 });
  const id = await client.submit([], "fast");
  expect((await client.status(id)).stage).toBe("queued");
  vi.advanceTimersByTime(2500);
  expect((await client.status(id)).stage).toBe("generating shape");
  vi.advanceTimersByTime(3000);
  expect((await client.status(id)).state).toBe("done");
});

it("errors on unknown job ids", async () => {
  const client = createMockClient();
  expect((await client.status("nope")).state).toBe("error");
});

it("serves the bundled sample model", () => {
  expect(createMockClient().modelUrl("anything")).toBe("/mock/sample.glb");
});
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd frontend && npm test -- src/api/mock.test.ts`
Expected: FAIL — "mock client not implemented yet (Task 7)".

- [ ] **Step 4: Write the implementation**

Replace `frontend/src/api/mock.ts`:

```ts
import type { ApiClient } from "./client";

const STAGES = ["queued", "GPU starting", "generating shape", "painting texture", "exporting"];

export function createMockClient(opts: { msPerStage?: number } = {}): ApiClient {
  const msPerStage = opts.msPerStage ?? 1500;
  const jobs = new Map<string, number>();
  let counter = 0;

  return {
    async submit() {
      const id = `mock-${++counter}`;
      jobs.set(id, Date.now());
      return id;
    },

    async status(jobId) {
      const start = jobs.get(jobId);
      if (start === undefined) return { state: "error", detail: "unknown job" };
      const idx = Math.floor((Date.now() - start) / msPerStage);
      if (idx >= STAGES.length) return { state: "done", stage: "done" };
      return { state: "running", stage: STAGES[idx] };
    },

    modelUrl() {
      return "/mock/sample.glb";
    },
  };
}
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd frontend && npm test`
Expected: all frontend tests pass (client 5 + mock 3).

- [ ] **Step 6: Commit**

```bash
git add frontend/src/api/mock.ts frontend/src/api/mock.test.ts frontend/public/mock/sample.glb
git commit -m "feat(frontend): mock API client with simulated stages and sample GLB"
```

---

### Task 8: useGeneration hook

**Files:**
- Create: `frontend/src/hooks/useGeneration.ts`
- Test: `frontend/src/hooks/useGeneration.test.ts`

**Interfaces:**
- Consumes: `ApiClient`.
- Produces: `GenerationState` discriminated union — `{phase:"idle"} | {phase:"submitting"} | {phase:"generating", stage:string, jobId:string} | {phase:"done", modelUrl:string, jobId:string} | {phase:"error", message:string}`; `useGeneration(client, pollMs = 2000)` returning `{ state, start(files, quality, views?), reset() }`.

- [ ] **Step 1: Write the failing tests**

`frontend/src/hooks/useGeneration.test.ts`:

```ts
import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { ApiClient } from "../api/client";
import type { StatusResponse } from "../types";
import { useGeneration } from "./useGeneration";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

const file = new File(["x"], "ring.png", { type: "image/png" });

function scriptedClient(statuses: StatusResponse[]): ApiClient {
  let i = 0;
  return {
    submit: vi.fn(async () => "fc-1"),
    status: vi.fn(async () => statuses[Math.min(i++, statuses.length - 1)]),
    modelUrl: (id) => `http://api.test/model/${id}.glb`,
  };
}

it("polls status until done and exposes the model url", async () => {
  const client = scriptedClient([
    { state: "running", stage: "generating shape" },
    { state: "done", stage: "done" },
  ]);
  const { result } = renderHook(() => useGeneration(client, 1000));
  await act(async () => {
    await result.current.start([file], "fast");
  });
  expect(result.current.state).toMatchObject({ phase: "generating", stage: "queued" });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  expect(result.current.state).toMatchObject({ phase: "generating", stage: "generating shape" });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  expect(result.current.state).toMatchObject({
    phase: "done",
    modelUrl: "http://api.test/model/fc-1.glb",
  });
});

it("reports submit failures", async () => {
  const client = scriptedClient([]);
  (client.submit as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("bad image"));
  const { result } = renderHook(() => useGeneration(client, 1000));
  await act(async () => {
    await result.current.start([file], "fast");
  });
  expect(result.current.state).toEqual({ phase: "error", message: "bad image" });
});

it("reports backend generation errors and reset returns to idle", async () => {
  const client = scriptedClient([{ state: "error", detail: "CUDA out of memory" }]);
  const { result } = renderHook(() => useGeneration(client, 1000));
  await act(async () => {
    await result.current.start([file], "high");
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  expect(result.current.state).toEqual({ phase: "error", message: "CUDA out of memory" });
  act(() => result.current.reset());
  expect(result.current.state).toEqual({ phase: "idle" });
});

it("keeps polling through transient status failures", async () => {
  const client = scriptedClient([{ state: "done", stage: "done" }]);
  (client.status as ReturnType<typeof vi.fn>)
    .mockRejectedValueOnce(new Error("network blip"))
    .mockResolvedValueOnce({ state: "done", stage: "done" });
  const { result } = renderHook(() => useGeneration(client, 1000));
  await act(async () => {
    await result.current.start([file], "fast");
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  expect(result.current.state.phase).toBe("generating");
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  expect(result.current.state.phase).toBe("done");
});
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd frontend && npm test -- src/hooks/useGeneration.test.ts`
Expected: FAIL — cannot resolve `./useGeneration`.

- [ ] **Step 3: Write the implementation**

`frontend/src/hooks/useGeneration.ts`:

```ts
import { useCallback, useEffect, useRef, useState } from "react";
import type { ApiClient } from "../api/client";
import type { Quality, ViewTag } from "../types";

export type GenerationState =
  | { phase: "idle" }
  | { phase: "submitting" }
  | { phase: "generating"; stage: string; jobId: string }
  | { phase: "done"; modelUrl: string; jobId: string }
  | { phase: "error"; message: string };

export function useGeneration(client: ApiClient, pollMs = 2000) {
  const [state, setState] = useState<GenerationState>({ phase: "idle" });
  const timer = useRef<number | undefined>(undefined);

  const stopPolling = () => {
    if (timer.current !== undefined) window.clearInterval(timer.current);
    timer.current = undefined;
  };

  const reset = useCallback(() => {
    stopPolling();
    setState({ phase: "idle" });
  }, []);

  const start = useCallback(
    async (files: File[], quality: Quality, views?: ViewTag[]) => {
      stopPolling();
      setState({ phase: "submitting" });
      let jobId: string;
      try {
        jobId = await client.submit(files, quality, views);
      } catch (e) {
        setState({ phase: "error", message: e instanceof Error ? e.message : "Submission failed" });
        return;
      }
      setState({ phase: "generating", stage: "queued", jobId });
      timer.current = window.setInterval(async () => {
        let s;
        try {
          s = await client.status(jobId);
        } catch {
          return; // transient network error — keep polling
        }
        if (s.state === "done") {
          stopPolling();
          setState({ phase: "done", jobId, modelUrl: client.modelUrl(jobId) });
        } else if (s.state === "error") {
          stopPolling();
          setState({ phase: "error", message: s.detail ?? "Generation failed" });
        } else {
          setState({ phase: "generating", stage: s.stage ?? "running", jobId });
        }
      }, pollMs);
    },
    [client, pollMs]
  );

  useEffect(() => stopPolling, []);

  return { state, start, reset };
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd frontend && npm test`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add frontend/src/hooks
git commit -m "feat(frontend): useGeneration hook with polling state machine"
```

---

### Task 9: UploadPanel component

**Files:**
- Create: `frontend/src/components/UploadPanel.tsx`
- Test: `frontend/src/components/UploadPanel.test.tsx`

**Interfaces:**
- Consumes: `Quality`, `ViewTag` types.
- Produces: `UploadPanel({ busy: boolean, onGenerate: (files: File[], quality: Quality, views?: ViewTag[]) => void })`. Client-side validation mirrors backend limits (Global Constraints). Passes `views` only for multi-view (2+ files).

- [ ] **Step 1: Write the failing tests**

`frontend/src/components/UploadPanel.test.tsx`:

```tsx
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { UploadPanel } from "./UploadPanel";

function pngFile(name = "ring.png") {
  return new File(["fake"], name, { type: "image/png" });
}

function setup(busy = false) {
  const onGenerate = vi.fn();
  render(<UploadPanel busy={busy} onGenerate={onGenerate} />);
  const input = screen.getByLabelText(/add photos/i);
  return { onGenerate, input };
}

async function upload(input: HTMLElement, files: File[]) {
  await userEvent.upload(input, files, { applyAccept: false });
}

it("enables generate after one valid image", async () => {
  const { input } = setup();
  expect(screen.getByRole("button", { name: /generate/i })).toBeDisabled();
  await upload(input, [pngFile()]);
  expect(screen.getByRole("button", { name: /generate/i })).toBeEnabled();
});

it("rejects unsupported file types", async () => {
  const { input } = setup();
  await upload(input, [new File(["x"], "doc.pdf", { type: "application/pdf" })]);
  expect(screen.getByRole("alert")).toHaveTextContent(/only JPEG, PNG, or WebP/i);
});

it("calls onGenerate without views for a single image", async () => {
  const { input, onGenerate } = setup();
  await upload(input, [pngFile()]);
  await userEvent.click(screen.getByLabelText(/high quality/i));
  await userEvent.click(screen.getByRole("button", { name: /generate/i }));
  expect(onGenerate).toHaveBeenCalledWith([expect.any(File)], "high", undefined);
});

it("assigns unique default views and passes them for multi-view", async () => {
  const { input, onGenerate } = setup();
  await upload(input, [pngFile("a.png"), pngFile("b.png")]);
  await userEvent.click(screen.getByRole("button", { name: /generate/i }));
  expect(onGenerate).toHaveBeenCalledWith(
    [expect.any(File), expect.any(File)],
    "fast",
    ["front", "back"]
  );
});

it("blocks generate when views are duplicated", async () => {
  const { input } = setup();
  await upload(input, [pngFile("a.png"), pngFile("b.png")]);
  await userEvent.selectOptions(screen.getByLabelText(/view angle for b.png/i), "front");
  expect(screen.getByRole("button", { name: /generate/i })).toBeDisabled();
  expect(screen.getByText(/unique angle/i)).toBeInTheDocument();
});

it("disables generate while busy", async () => {
  const { input } = setup(true);
  await upload(input, [pngFile()]);
  expect(screen.getByRole("button", { name: /generate/i })).toBeDisabled();
});
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd frontend && npm test -- src/components/UploadPanel.test.tsx`
Expected: FAIL — cannot resolve `./UploadPanel`.

- [ ] **Step 3: Write the implementation**

`frontend/src/components/UploadPanel.tsx`:

```tsx
import { useState } from "react";
import type { Quality, ViewTag } from "../types";

const VIEW_OPTIONS: ViewTag[] = ["front", "back", "left", "right"];
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_BYTES = 10 * 1024 * 1024;
const MAX_FILES = 4;

interface Entry {
  file: File;
  view: ViewTag;
  previewUrl: string;
}

interface Props {
  busy: boolean;
  onGenerate: (files: File[], quality: Quality, views?: ViewTag[]) => void;
}

function nextFreeView(entries: Entry[]): ViewTag {
  const used = new Set(entries.map((e) => e.view));
  return VIEW_OPTIONS.find((v) => !used.has(v)) ?? "front";
}

export function UploadPanel({ busy, onGenerate }: Props) {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [quality, setQuality] = useState<Quality>("fast");
  const [error, setError] = useState<string | null>(null);

  function addFiles(list: FileList | null) {
    if (!list) return;
    const next = [...entries];
    for (const file of Array.from(list)) {
      if (next.length >= MAX_FILES) {
        setError(`At most ${MAX_FILES} photos per generation.`);
        return;
      }
      if (!ALLOWED_TYPES.includes(file.type)) {
        setError(`${file.name}: only JPEG, PNG, or WebP images are supported.`);
        return;
      }
      if (file.size > MAX_BYTES) {
        setError(`${file.name}: larger than the 10MB limit.`);
        return;
      }
      next.push({ file, view: nextFreeView(next), previewUrl: URL.createObjectURL(file) });
    }
    setError(null);
    setEntries(next);
  }

  function setView(index: number, view: ViewTag) {
    setEntries(entries.map((e, i) => (i === index ? { ...e, view } : e)));
  }

  function remove(index: number) {
    URL.revokeObjectURL(entries[index].previewUrl);
    setEntries(entries.filter((_, i) => i !== index));
  }

  const multiview = entries.length > 1;
  const views = entries.map((e) => e.view);
  const viewsValid =
    !multiview || (new Set(views).size === views.length && views.includes("front"));
  const canGenerate = entries.length > 0 && viewsValid && !busy;

  return (
    <section className="upload-panel">
      <label className="file-input">
        Add photos
        <input
          type="file"
          accept="image/jpeg,image/png,image/webp"
          multiple
          hidden
          onChange={(e) => {
            addFiles(e.target.files);
            e.target.value = "";
          }}
        />
      </label>

      <ul className="entries">
        {entries.map((entry, i) => (
          <li key={entry.previewUrl} className="entry">
            <img src={entry.previewUrl} alt={entry.file.name} />
            <span className="filename">{entry.file.name}</span>
            {multiview && (
              <select
                aria-label={`View angle for ${entry.file.name}`}
                value={entry.view}
                onChange={(e) => setView(i, e.target.value as ViewTag)}
              >
                {VIEW_OPTIONS.map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
              </select>
            )}
            <button type="button" aria-label={`Remove ${entry.file.name}`} onClick={() => remove(i)}>
              ×
            </button>
          </li>
        ))}
      </ul>

      {multiview && !viewsValid && (
        <p className="hint">Give each photo a unique angle, and include a front view.</p>
      )}

      <fieldset className="quality-toggle">
        <legend>Quality</legend>
        <label>
          <input
            type="radio"
            name="quality"
            checked={quality === "fast"}
            onChange={() => setQuality("fast")}
          />
          Fast preview (~30–60s)
        </label>
        <label>
          <input
            type="radio"
            name="quality"
            checked={quality === "high"}
            onChange={() => setQuality("high")}
          />
          High quality (~2–3 min)
        </label>
      </fieldset>
      {multiview && quality === "fast" && (
        <p className="hint">
          Multi-view fast mode runs the larger multi-view model with fewer steps — a bit slower
          than single-photo fast.
        </p>
      )}

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      <button
        className="generate"
        disabled={!canGenerate}
        onClick={() =>
          onGenerate(
            entries.map((e) => e.file),
            quality,
            multiview ? views : undefined
          )
        }
      >
        Generate 3D model
      </button>
    </section>
  );
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd frontend && npm test`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add frontend/src/components/UploadPanel.tsx frontend/src/components/UploadPanel.test.tsx
git commit -m "feat(frontend): upload panel with view tagging and quality toggle"
```

---

### Task 10: GenerationProgress component

**Files:**
- Create: `frontend/src/components/GenerationProgress.tsx`
- Test: `frontend/src/components/GenerationProgress.test.tsx`

**Interfaces:**
- Consumes: `GenerationState` from `useGeneration`.
- Produces: `GenerationProgress({ state: GenerationState, onRetry: () => void })`. Maps backend stage strings to friendly labels; `queued` explicitly mentions GPU cold start.

- [ ] **Step 1: Write the failing tests**

`frontend/src/components/GenerationProgress.test.tsx`:

```tsx
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { GenerationProgress } from "./GenerationProgress";

it("renders nothing when idle", () => {
  const { container } = render(<GenerationProgress state={{ phase: "idle" }} onRetry={() => {}} />);
  expect(container).toBeEmptyDOMElement();
});

it("explains the cold start while queued", () => {
  render(
    <GenerationProgress
      state={{ phase: "generating", stage: "queued", jobId: "fc-1" }}
      onRetry={() => {}}
    />
  );
  expect(screen.getByText(/gpu/i)).toBeInTheDocument();
});

it("shows a friendly label for known stages", () => {
  render(
    <GenerationProgress
      state={{ phase: "generating", stage: "painting texture", jobId: "fc-1" }}
      onRetry={() => {}}
    />
  );
  expect(screen.getByText(/painting texture/i)).toBeInTheDocument();
});

it("shows errors with a retry button", async () => {
  const onRetry = vi.fn();
  render(
    <GenerationProgress state={{ phase: "error", message: "CUDA out of memory" }} onRetry={onRetry} />
  );
  expect(screen.getByRole("alert")).toHaveTextContent("CUDA out of memory");
  await userEvent.click(screen.getByRole("button", { name: /try again/i }));
  expect(onRetry).toHaveBeenCalled();
});
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd frontend && npm test -- src/components/GenerationProgress.test.tsx`
Expected: FAIL — cannot resolve `./GenerationProgress`.

- [ ] **Step 3: Write the implementation**

`frontend/src/components/GenerationProgress.tsx`:

```tsx
import type { GenerationState } from "../hooks/useGeneration";

const STAGE_LABELS: Record<string, string> = {
  queued: "Waiting for a GPU — the first request can take about a minute while one spins up",
  "GPU starting": "GPU starting up…",
  preprocessing: "Preparing your photos",
  "generating shape": "Generating the 3D shape",
  "painting texture": "Painting texture",
  exporting: "Exporting the model",
};

interface Props {
  state: GenerationState;
  onRetry: () => void;
}

export function GenerationProgress({ state, onRetry }: Props) {
  if (state.phase === "idle") return null;

  if (state.phase === "error") {
    return (
      <div className="progress error-box" role="alert">
        <p>{state.message}</p>
        <button onClick={onRetry}>Try again</button>
      </div>
    );
  }

  if (state.phase === "done") {
    return <p className="progress done">Model ready — drag to rotate, scroll to zoom.</p>;
  }

  const label =
    state.phase === "submitting"
      ? "Uploading photos…"
      : STAGE_LABELS[state.stage] ?? state.stage;

  return (
    <div className="progress">
      <span className="spinner" aria-hidden="true" />
      <p>{label}</p>
    </div>
  );
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd frontend && npm test`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add frontend/src/components/GenerationProgress.tsx frontend/src/components/GenerationProgress.test.tsx
git commit -m "feat(frontend): generation progress panel with stage labels and retry"
```

---

### Task 11: ViewerPanel + ProductPageMock

**Files:**
- Create: `frontend/src/model-viewer.d.ts`, `frontend/src/components/ViewerPanel.tsx`, `frontend/src/components/ProductPageMock.tsx`
- Test: `frontend/src/components/ViewerPanel.test.tsx`

**Interfaces:**
- Consumes: a `modelUrl: string` (from `useGeneration` done-state or the sample asset).
- Produces: `ViewerPanel({ modelUrl, alt? })` (viewer + GLB download link); `ProductPageMock({ modelUrl })` (fake jewelry store page embedding a viewer).

- [ ] **Step 1: Type declaration for the custom element**

`frontend/src/model-viewer.d.ts`:

```ts
import type * as React from "react";

declare global {
  namespace React.JSX {
    interface IntrinsicElements {
      "model-viewer": React.DetailedHTMLProps<
        React.HTMLAttributes<HTMLElement>,
        HTMLElement
      > & {
        src?: string;
        alt?: string;
        ar?: boolean;
        "camera-controls"?: boolean;
        "auto-rotate"?: boolean;
        "shadow-intensity"?: string | number;
      };
    }
  }
}
```

- [ ] **Step 2: Write the failing test**

`frontend/src/components/ViewerPanel.test.tsx`:

```tsx
import { render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";

vi.mock("@google/model-viewer", () => ({})); // needs WebGL; not loadable in jsdom

import { ViewerPanel } from "./ViewerPanel";

it("renders the model and a download link", () => {
  const { container } = render(<ViewerPanel modelUrl="http://api.test/model/fc-1.glb" />);
  const viewer = container.querySelector("model-viewer");
  expect(viewer).not.toBeNull();
  expect(viewer!.getAttribute("src")).toBe("http://api.test/model/fc-1.glb");
  const link = screen.getByRole("link", { name: /download/i });
  expect(link).toHaveAttribute("href", "http://api.test/model/fc-1.glb");
  expect(link).toHaveAttribute("download");
});
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cd frontend && npm test -- src/components/ViewerPanel.test.tsx`
Expected: FAIL — cannot resolve `./ViewerPanel`.

- [ ] **Step 4: Write the implementations**

`frontend/src/components/ViewerPanel.tsx`:

```tsx
import "@google/model-viewer";

interface Props {
  modelUrl: string;
  alt?: string;
}

export function ViewerPanel({ modelUrl, alt = "Generated 3D model" }: Props) {
  return (
    <div className="viewer-panel">
      <model-viewer
        src={modelUrl}
        alt={alt}
        camera-controls
        auto-rotate
        ar
        shadow-intensity="1"
        style={{ width: "100%", height: "420px" }}
      />
      <a className="download" href={modelUrl} download="model.glb">
        Download GLB
      </a>
    </div>
  );
}
```

`frontend/src/components/ProductPageMock.tsx`:

```tsx
import "@google/model-viewer";

interface Props {
  modelUrl: string;
}

export function ProductPageMock({ modelUrl }: Props) {
  return (
    <div className="storefront">
      <header className="store-header">
        <span className="store-logo">AURELIA</span>
        <nav>Rings · Necklaces · Earrings · Watches</nav>
      </header>
      <main className="product-page">
        <div className="product-media">
          <model-viewer
            src={modelUrl}
            alt="Product in 3D"
            camera-controls
            auto-rotate
            ar
            shadow-intensity="1"
            style={{ width: "100%", height: "480px" }}
          />
          <p className="media-hint">Drag to rotate · scroll to zoom · tap the AR icon on your phone</p>
        </div>
        <div className="product-info">
          <h1>Aurora Ring</h1>
          <p className="price">$1,290</p>
          <p className="desc">
            18k gold band with a brilliant-cut stone. Explore every angle in 3D — or view it in
            your own space with AR.
          </p>
          <button className="add-to-cart">Add to cart</button>
          <p className="fine-print">Free shipping · 30-day returns</p>
        </div>
      </main>
    </div>
  );
}
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd frontend && npm test`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add frontend/src/model-viewer.d.ts frontend/src/components/ViewerPanel.tsx frontend/src/components/ViewerPanel.test.tsx frontend/src/components/ProductPageMock.tsx
git commit -m "feat(frontend): model-viewer panel and mock storefront product page"
```

---

### Task 12: App wiring, styles, and mock-mode verification

**Files:**
- Modify: `frontend/src/App.tsx`, `frontend/src/App.css`, `frontend/src/index.css`, `frontend/index.html`
- Delete: `frontend/src/assets/react.svg` usage (scaffold demo content)

**Interfaces:**
- Consumes: everything from Tasks 6–11.
- Produces: the complete app — Generator tab (upload → progress → viewer) and Store preview tab (ProductPageMock with generated model or bundled sample).

- [ ] **Step 1: Replace App.tsx**

```tsx
import { useMemo, useState } from "react";
import { createClient } from "./api/client";
import { useGeneration } from "./hooks/useGeneration";
import { UploadPanel } from "./components/UploadPanel";
import { GenerationProgress } from "./components/GenerationProgress";
import { ViewerPanel } from "./components/ViewerPanel";
import { ProductPageMock } from "./components/ProductPageMock";
import "./App.css";

const SAMPLE_MODEL = "/mock/sample.glb";

export default function App() {
  const client = useMemo(createClient, []);
  const { state, start, reset } = useGeneration(client);
  const [tab, setTab] = useState<"generate" | "storefront">("generate");
  const modelUrl = state.phase === "done" ? state.modelUrl : null;

  return (
    <div className="app">
      <header className="app-header">
        <h1>Photo → 3D</h1>
        <nav>
          <button className={tab === "generate" ? "active" : ""} onClick={() => setTab("generate")}>
            Generator
          </button>
          <button
            className={tab === "storefront" ? "active" : ""}
            onClick={() => setTab("storefront")}
          >
            Store preview
          </button>
        </nav>
      </header>
      {tab === "generate" ? (
        <main className="generate-tab">
          <UploadPanel
            busy={state.phase === "submitting" || state.phase === "generating"}
            onGenerate={start}
          />
          <GenerationProgress state={state} onRetry={reset} />
          {modelUrl && <ViewerPanel modelUrl={modelUrl} />}
        </main>
      ) : (
        <ProductPageMock modelUrl={modelUrl ?? SAMPLE_MODEL} />
      )}
    </div>
  );
}
```

- [ ] **Step 2: Replace index.css and App.css**

`frontend/src/index.css`:

```css
* {
  box-sizing: border-box;
}
body {
  margin: 0;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  background: #f6f6f8;
  color: #1c1c22;
}
```

`frontend/src/App.css`:

```css
.app {
  max-width: 960px;
  margin: 0 auto;
  padding: 0 1rem 3rem;
}
.app-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 1.25rem 0;
}
.app-header h1 {
  font-size: 1.4rem;
  margin: 0;
}
.app-header nav button {
  background: none;
  border: 1px solid #d4d4dc;
  border-radius: 999px;
  padding: 0.4rem 1rem;
  margin-left: 0.5rem;
  cursor: pointer;
  font-size: 0.9rem;
}
.app-header nav button.active {
  background: #1c1c22;
  color: #fff;
  border-color: #1c1c22;
}
.upload-panel {
  background: #fff;
  border: 1px solid #e4e4ea;
  border-radius: 12px;
  padding: 1.25rem;
  display: flex;
  flex-direction: column;
  gap: 0.9rem;
}
.file-input {
  display: inline-block;
  border: 2px dashed #b9b9c6;
  border-radius: 10px;
  padding: 1.5rem;
  text-align: center;
  cursor: pointer;
  color: #55555f;
}
.entries {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}
.entry {
  display: flex;
  align-items: center;
  gap: 0.6rem;
}
.entry img {
  width: 48px;
  height: 48px;
  object-fit: cover;
  border-radius: 6px;
}
.entry .filename {
  flex: 1;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.quality-toggle {
  border: 1px solid #e4e4ea;
  border-radius: 8px;
  display: flex;
  gap: 1.25rem;
  padding: 0.75rem 1rem;
}
.quality-toggle label {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  cursor: pointer;
}
.hint {
  color: #6a6a76;
  font-size: 0.85rem;
  margin: 0;
}
.error {
  color: #b3261e;
  margin: 0;
}
button.generate {
  background: #4338ca;
  color: #fff;
  border: none;
  border-radius: 8px;
  padding: 0.7rem 1.2rem;
  font-size: 1rem;
  cursor: pointer;
}
button.generate:disabled {
  background: #b9b9c6;
  cursor: not-allowed;
}
.progress {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  margin-top: 1rem;
}
.progress.error-box {
  color: #b3261e;
  flex-direction: column;
  align-items: flex-start;
}
.spinner {
  width: 18px;
  height: 18px;
  border: 3px solid #d4d4dc;
  border-top-color: #4338ca;
  border-radius: 50%;
  animation: spin 0.9s linear infinite;
}
@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}
.viewer-panel {
  margin-top: 1.25rem;
  background: #fff;
  border: 1px solid #e4e4ea;
  border-radius: 12px;
  padding: 1rem;
}
.viewer-panel .download {
  display: inline-block;
  margin-top: 0.6rem;
}
.store-header {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  padding: 1rem 0;
  border-bottom: 1px solid #e4e4ea;
  margin-bottom: 1.5rem;
}
.store-logo {
  font-size: 1.3rem;
  letter-spacing: 0.3em;
  font-weight: 600;
}
.store-header nav {
  color: #6a6a76;
  font-size: 0.9rem;
}
.product-page {
  display: grid;
  grid-template-columns: 1.2fr 1fr;
  gap: 2rem;
}
@media (max-width: 720px) {
  .product-page {
    grid-template-columns: 1fr;
  }
}
.product-media {
  background: #fff;
  border-radius: 12px;
  border: 1px solid #e4e4ea;
  padding: 0.5rem;
}
.media-hint {
  text-align: center;
  color: #6a6a76;
  font-size: 0.8rem;
}
.product-info h1 {
  margin: 0 0 0.25rem;
}
.price {
  font-size: 1.3rem;
  font-weight: 600;
}
.add-to-cart {
  background: #1c1c22;
  color: #fff;
  border: none;
  border-radius: 8px;
  padding: 0.8rem 2rem;
  font-size: 1rem;
  cursor: pointer;
}
.fine-print {
  color: #6a6a76;
  font-size: 0.85rem;
}
```

In `frontend/index.html`, set `<title>Photo → 3D demo</title>`. Remove the scaffold's demo content references if any remain (`src/assets/react.svg` import in App.tsx is gone with the rewrite; delete `frontend/src/assets/react.svg` if unused).

- [ ] **Step 3: Full test suite + type check**

Run: `cd frontend && npm test && npx tsc -b`
Expected: all tests pass; no type errors.

- [ ] **Step 4: Manual verification in mock mode**

Run: `cd frontend && VITE_MOCK_API=1 npm run dev`
Then verify in the browser (or ask the user to): upload a photo → stages advance every ~1.5s → duck sample model renders and rotates; Store preview tab shows the storefront with the model; download link works.

- [ ] **Step 5: Commit**

```bash
git add frontend
git commit -m "feat(frontend): wire app tabs, styling, and mock-mode demo flow"
```

---

### Task 13: End-to-end verification against the deployed backend

**Files:**
- Create: `frontend/.env.local` (not committed — gitignored), `README.md`

**Interfaces:**
- Consumes: deployed URL from `backend/DEPLOYMENT.md` (Task 5), complete frontend (Task 12).

- [ ] **Step 1: Point the frontend at the real backend**

`frontend/.env.local`:

```
VITE_API_BASE_URL=https://<workspace>--photo-to-3d-api.modal.run
```

(Actual URL from `backend/DEPLOYMENT.md`.)

- [ ] **Step 2: Manual E2E checklist**

Run: `cd frontend && npm run dev` and walk through with the user (real product photos give the best assessment — ask them for one; fall back to the smoke-test image):

- [ ] Single photo, Fast: stages progress honestly, model appears in ~1–2 min cold / <1 min warm.
- [ ] Single photo, High quality: textured result, ~2–4 min.
- [ ] Two photos (front + back tagged), Fast: multi-view path works; UI shows the multi-view speed note.
- [ ] Validation: a .pdf and an oversized file are rejected with readable messages.
- [ ] Store preview tab shows the generated model in the product page; Download GLB works.
- [ ] No CORS errors in the browser console.

- [ ] **Step 3: Write the README**

`README.md`:

```markdown
# Photo → 3D ecommerce demo

Turns product photos into interactive 3D assets (Hunyuan3D-2 on Modal serverless
GPUs) and shows them in a mock store product page. Spec and plan in `docs/superpowers/`.

## Run the frontend

    cd frontend
    npm install
    npm run dev                      # real backend (needs .env.local, see below)
    VITE_MOCK_API=1 npm run dev      # UI demo without GPU credits

`.env.local`: `VITE_API_BASE_URL=<your Modal URL>` — see `backend/DEPLOYMENT.md`.

## Backend

    cd backend
    python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
    .venv/bin/pytest                     # unit tests (no GPU needed)
    .venv/bin/modal deploy modal_app.py  # deploy (needs `modal token new` once)

## Usage

1 photo → single-image model. 2–4 photos tagged front/back/left/right → multi-view
model. Toggle Fast preview vs High quality per generation.
```

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: README with run instructions for frontend and backend"
```

# Local Inference Pivot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the cloud GPU backend with a local FastAPI + TripoSR server; remove every cloud-provider reference from the project.

**Architecture:** Same two-tier shape and API contract as v1. A single `uvicorn` process on :8000 serves the FastAPI app; one worker thread runs TripoSR (CUDA if available, else CPU). Frontend untouched.

**Tech Stack:** FastAPI, uvicorn, TripoSR (vendored from GitHub), torch ≥ 2.6, rembg, trimesh, pytest.

**Spec:** `docs/superpowers/specs/2026-07-16-photo-to-3d-demo-design.md` (v2)

## Global Constraints

- API contract unchanged: `POST /generate` → `{"job_id"}`, `GET /status/{job_id}` → `{"state","stage","detail"}`, `GET /model/{job_id}.glb`; 422 shape `{"detail": {"code","message"}}` for ALL validation failures.
- Job ids: `loc-<uuid4 hex>`; regex `^loc-[a-f0-9]{32}$` guards status/model routes.
- Stage strings: `queued`, `preprocessing`, `generating shape`, `exporting`, `done` / `failed`.
- Multi-view requests → 422 code `multiview_unsupported` (validation still runs first, so v1 codes like `bad_view` still apply to malformed multi-view input).
- Quality: `fast` → marching-cubes resolution 128, `high` → 256.
- `validation.py` and its tests are reused verbatim — do not modify.
- No cloud-provider (Modal) references may remain in code, deps, README, or env files after Task 15. The v1 plan document gets a SUPERSEDED banner (history stays; active references go).
- Handlers/worker read `run_engine`, `jobs`, `OUTPUTS_DIR` as module attributes at call time (tests monkeypatch them).
- All commands from repo root `/home/david/Documents/3d_from_photo`; backend venv `backend/.venv`.

---

### Task 14: Local FastAPI server + TripoSR engine + tests

**Files:**
- Create: `backend/local_server.py`, `backend/triposr_engine.py`, `backend/requirements-local.txt`, `backend/run_local.sh`
- Test: `backend/tests/test_local_api.py`
- Modify: `.gitignore` (add `backend/outputs/` and `backend/vendor/`)

**Interfaces:**
- Consumes: `validate_request`, `ImageInput`, `ValidationError` from `validation.py` (unchanged).
- Produces: `web_app` (FastAPI), `run_engine(image_bytes, quality, out_path, set_stage)` seam, `jobs` dict, `job_queue` (Queue) — tests rely on `job_queue.join()` for determinism.
- `triposr_engine.run_generation(image_bytes: bytes, quality: str, out_path: str, set_stage)` — heavy imports inside the function; vendored TripoSR on `sys.path`.

- [ ] **Step 1: Write the failing tests**

`backend/tests/test_local_api.py`:

```python
import io

import pytest
from fastapi.testclient import TestClient

import local_server


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(local_server, "OUTPUTS_DIR", tmp_path)

    def fake_engine(image_bytes, quality, out_path, set_stage):
        set_stage("preprocessing")
        set_stage("generating shape")
        set_stage("exporting")
        with open(out_path, "wb") as f:
            f.write(b"glTF-fake-" + quality.encode())

    monkeypatch.setattr(local_server, "run_engine", fake_engine)
    return TestClient(local_server.web_app)


def png(name="ring.png"):
    return ("images", (name, io.BytesIO(b"\x89PNG-fake"), "image/png"))


def submit(client, **data):
    resp = client.post("/generate", files=[png()], data={"quality": "fast", **data})
    return resp


def test_generate_returns_job_id_and_completes(client):
    resp = submit(client)
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]
    assert job_id.startswith("loc-")
    local_server.job_queue.join()
    body = client.get(f"/status/{job_id}").json()
    assert body == {"state": "done", "stage": "done", "detail": None}


def test_model_serves_glb_after_completion(client):
    job_id = submit(client).json()["job_id"]
    local_server.job_queue.join()
    resp = client.get(f"/model/{job_id}.glb")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "model/gltf-binary"
    assert resp.content == b"glTF-fake-fast"


def test_engine_failure_reports_error_state(client, monkeypatch):
    def boom(image_bytes, quality, out_path, set_stage):
        set_stage("generating shape")
        raise RuntimeError("out of memory")

    monkeypatch.setattr(local_server, "run_engine", boom)
    job_id = submit(client).json()["job_id"]
    local_server.job_queue.join()
    body = client.get(f"/status/{job_id}").json()
    assert body["state"] == "error"
    assert "out of memory" in body["detail"]


def test_multiview_rejected_with_clear_code(client):
    resp = client.post(
        "/generate",
        files=[png("a.png"), png("b.png")],
        data={"quality": "fast", "views": ["front", "back"]},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "multiview_unsupported"


def test_bad_view_tags_still_use_v1_codes(client):
    resp = client.post(
        "/generate", files=[png("a.png"), png("b.png")], data={"quality": "fast"}
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "bad_view"


def test_generate_rejects_bad_type(client):
    resp = client.post(
        "/generate",
        files=[("images", ("doc.pdf", io.BytesIO(b"%PDF"), "application/pdf"))],
        data={"quality": "fast"},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "bad_type"


def test_missing_images_field_uses_error_contract(client):
    resp = client.post("/generate", data={"quality": "fast"})
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "invalid_request"


def test_unknown_and_malformed_job_ids_404(client):
    assert client.get("/status/loc-" + "0" * 32).status_code == 404
    assert client.get("/status/notajob").status_code == 404
    assert client.get("/model/notajob.glb").status_code == 404
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd backend && .venv/bin/pytest tests/test_local_api.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'local_server'`.

- [ ] **Step 3: Write the server**

`backend/local_server.py`:

```python
"""Local photo-to-3D API: FastAPI + one worker thread running TripoSR."""
from __future__ import annotations

import os
import re
import threading
import uuid
from pathlib import Path
from queue import Queue

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from validation import ImageInput, ValidationError, validate_request

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
JOB_ID_RE = re.compile(r"^loc-[a-f0-9]{32}$")

jobs: dict[str, dict] = {}
job_queue: Queue = Queue()


def run_engine(image_bytes: bytes, quality: str, out_path: str, set_stage) -> None:
    from triposr_engine import run_generation

    run_generation(image_bytes, quality, out_path, set_stage)


def _worker() -> None:
    while True:
        job_id, image_bytes, quality = job_queue.get()

        def set_stage(stage: str) -> None:
            jobs[job_id]["stage"] = stage

        try:
            Path(OUTPUTS_DIR).mkdir(parents=True, exist_ok=True)
            run_engine(image_bytes, quality, str(Path(OUTPUTS_DIR) / f"{job_id}.glb"), set_stage)
            jobs[job_id].update(state="done", stage="done")
        except Exception as e:  # worker must never die
            jobs[job_id].update(state="error", stage="failed", detail=str(e)[:500])
        finally:
            job_queue.task_done()


threading.Thread(target=_worker, daemon=True).start()

web_app = FastAPI(title="photo-to-3d-local")
web_app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get(
        "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


@web_app.exception_handler(RequestValidationError)
async def request_validation_handler(request, exc):
    first = exc.errors()[0] if exc.errors() else {}
    return JSONResponse(
        status_code=422,
        content={"detail": {"code": "invalid_request", "message": str(first.get("msg", "invalid request"))}},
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
    if req.multiview:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "multiview_unsupported",
                "message": "Local generation supports a single photo for now — upload one image.",
            },
        )
    job_id = f"loc-{uuid.uuid4().hex}"
    jobs[job_id] = {"state": "running", "stage": "queued", "detail": None}
    job_queue.put((job_id, blobs[0], req.quality))
    return {"job_id": job_id}


@web_app.get("/status/{job_id}")
def status(job_id: str):
    if not JOB_ID_RE.match(job_id) or job_id not in jobs:
        raise HTTPException(status_code=404, detail="unknown job")
    j = jobs[job_id]
    return {"state": j["state"], "stage": j["stage"], "detail": j.get("detail")}


@web_app.get("/model/{job_id}.glb")
def model_file(job_id: str):
    if not JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=404, detail="unknown job")
    path = Path(OUTPUTS_DIR) / f"{job_id}.glb"
    if not path.exists():
        raise HTTPException(status_code=404, detail="model not ready")
    return Response(content=path.read_bytes(), media_type="model/gltf-binary")
```

- [ ] **Step 4: Write the engine**

`backend/triposr_engine.py`:

```python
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
    model, device = _load_model()
    scene_codes = model([image], device=device)
    mesh = model.extract_mesh(scene_codes, True, resolution=MC_RESOLUTION[quality])[0]

    set_stage("exporting")
    mesh.export(out_path)
```

Implementer note: the `model(...)` / `extract_mesh(...)` call shapes mirror the
vendored repo's `run.py`. After Step 6's clone, compare against
`backend/vendor/TripoSR/run.py` and minimally adapt THIS file if the vendored
version differs — the `run_generation` signature must not change.

- [ ] **Step 5: Support files**

`backend/requirements-local.txt`:

```
# install torch first (large; CUDA-enabled default wheel works on CPU too):
#   .venv/bin/pip install torch>=2.6
# then: .venv/bin/pip install -r requirements-local.txt
uvicorn
rembg
onnxruntime
trimesh
huggingface_hub
omegaconf
einops
transformers
imageio
git+https://github.com/tatsy/torchmcubes.git
```

`backend/run_local.sh`:

```bash
#!/bin/bash
cd "$(dirname "$0")"
exec .venv/bin/uvicorn local_server:web_app --host 127.0.0.1 --port 8000
```

`chmod +x backend/run_local.sh`. Append to `.gitignore`: `backend/outputs/` and `backend/vendor/`.

- [ ] **Step 6: Vendor TripoSR (code only, no weights)**

Run: `git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR /home/david/Documents/3d_from_photo/backend/vendor/TripoSR` (fallback org: `stability-AI` if that 404s). Then compare engine call shapes per Step 4's note.

- [ ] **Step 7: Run tests to verify they pass**

Run: `cd backend && .venv/bin/pytest -v`
Expected: validation 11 + local api 8 pass (plus v1 api/routing tests still present until Task 15 removes them — they must still pass here; total 36).

- [ ] **Step 8: Commit**

```bash
git add backend/local_server.py backend/triposr_engine.py backend/requirements-local.txt backend/run_local.sh backend/tests/test_local_api.py .gitignore
git commit -m "feat(backend): local FastAPI + TripoSR inference server"
```

---

### Task 15: Remove all cloud-provider references + docs

**Files:**
- Delete: `backend/modal_app.py`, `backend/weights.py`, `backend/generation.py`, `backend/routing.py`, `backend/tests/test_api.py`, `backend/tests/test_routing.py`, `frontend/.env.local`, `.modal.toml` (repo copy of the auth token)
- Modify: `backend/requirements-dev.txt` (drop `modal`, add `uvicorn`), `README.md` (rewrite backend section for local server + GPU driver steps), `docs/superpowers/plans/2026-07-16-photo-to-3d-demo.md` (SUPERSEDED banner at top only)

**Interfaces:**
- Consumes: Task 14's server (must keep passing).
- Produces: a repo with zero Modal references outside git history and the banner line.

- [ ] **Step 1: Delete files + scrub deps**

```bash
git rm backend/modal_app.py backend/weights.py backend/generation.py backend/routing.py backend/tests/test_api.py backend/tests/test_routing.py
rm -f frontend/.env.local .modal.toml
backend/.venv/bin/pip uninstall -y modal
```

In `backend/requirements-dev.txt`: remove the `modal>=1.0` line; ensure `uvicorn` present.

- [ ] **Step 2: README rewrite**

Replace README.md content:

```markdown
# Photo → 3D ecommerce demo

Turns product photos into interactive 3D assets — fully locally (TripoSR,
MIT-licensed) — and shows them in a mock store product page. Spec and plans in
`docs/superpowers/`.

## Run the backend (local inference)

    cd backend
    python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
    .venv/bin/pip install "torch>=2.6"          # ~2.5GB, CUDA-enabled; runs on CPU too
    .venv/bin/pip install -r requirements-local.txt
    git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR vendor/TripoSR
    ./run_local.sh                               # serves http://localhost:8000

First generation downloads TripoSR weights (~1.6GB) and a background-removal
model (~170MB); they are cached afterward. Without a working NVIDIA driver the
server runs on CPU (~1–4 min per model). Tests: `.venv/bin/pytest` (no GPU or
downloads needed).

## Run the frontend

    cd frontend
    npm install
    npm run dev                      # talks to http://localhost:8000 by default
    VITE_MOCK_API=1 npm run dev      # UI demo without any backend

## Usage

Upload one product photo (multi-view is not supported by the local model —
the API returns a clear error for 2+ photos). Toggle Fast preview
(mesh resolution 128) vs High quality (256). View the result in 3D, download
the GLB, or open the Store preview tab.

## Enabling the GPU (Debian 13 + Secure Boot)

The server auto-detects CUDA. To get it (RTX 3050 Mobile):

    sudo apt install nvidia-driver nvidia-kernel-dkms

Then either disable Secure Boot in firmware, or enroll the DKMS signing key:

    sudo mokutil --import /var/lib/dkms/mok.pub   # choose a one-time password
    # reboot -> MOK Manager appears -> Enroll MOK -> enter that password

Verify with `nvidia-smi`, then restart `./run_local.sh` — generations move to
the GPU automatically (seconds instead of minutes).
```

- [ ] **Step 3: SUPERSEDED banner**

At the very top of `docs/superpowers/plans/2026-07-16-photo-to-3d-demo.md` (after the title line) insert:

```markdown
> **SUPERSEDED (2026-07-16):** the cloud-GPU backend this plan built (Tasks 3-5)
> was replaced the same day by a local inference server — see
> `2026-07-16-local-inference-pivot.md`. Frontend tasks (6-12) remain accurate.
```

- [ ] **Step 4: Verify nothing references the provider and suites pass**

Run: `grep -ri modal --include="*.py" --include="*.ts" --include="*.tsx" --include="*.md" --include="*.txt" --include="*.sh" --include="*.local" . | grep -v node_modules | grep -v docs/superpowers/plans/2026-07-16-photo-to-3d-demo.md | grep -v .venv | grep -v vendor`
Expected: no output (model-viewer contains "model", hence `-i modal` not `-i moda`; banner file excluded).
Run: `cd backend && .venv/bin/pytest -v` → validation 11 + local api 8 = 19 pass.
Run: `cd frontend && npm test` → 29 pass (frontend untouched).

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "refactor: remove cloud provider entirely; document local-only workflow"
```

---

### Task 16: Real-image smoke test on the local server (controller-run)

- [ ] Install torch + requirements-local + vendor clone (per README steps).
- [ ] Start `./run_local.sh` in the background; wait for uvicorn startup line.
- [ ] Generate from `test_images/61P1wpPqv7L._AC_UY1000_.jpg` (fast) and `test_images/beautiful-flowers-lotus.webp` (high) via curl; poll status; verify `glTF` magic bytes and non-trivial file size; record timings (CPU expected: 1–4 min each; first run adds weight download).
- [ ] User verifies in the browser (dev server restart required to drop the deleted `.env.local`).
- [ ] Update `.superpowers/sdd/progress.md`; final whole-branch review; merge decision with user.

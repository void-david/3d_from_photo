# Photo-to-3D Ecommerce Demo — Design Spec

**Date:** 2026-07-16 (v2 — local-inference pivot, same day)
**Status:** v2 approved by user directive ("remove the cloud provider, use my laptop GPU")

## Purpose

A sales demo for jewelry, clothing, and general ecommerce stores: upload product
photos, generate an interactive 3D asset, and show it embedded in a mock product
page — "this is what your customers would see." Runs entirely on the
developer's machine: no cloud accounts, no billing, no external inference
services.

## v2 pivot — why local inference

v1 ran Hunyuan3D-2 on a serverless cloud GPU provider. It was abandoned after
one day of real use: the card-free GPU tier suffered container preemptions
mid-generation (15-minute "fast" runs), the workspace was disabled when free
credits ran out, and removing a payment method required a support ticket. The
user chose to eliminate the cloud dependency entirely.

v2 replaces the cloud backend with a local FastAPI server and swaps the model
to **TripoSR** (stabilityai/TripoSR):

- **Fits the hardware:** runs in ~2-3GB VRAM (RTX 3050 Mobile, 4GB) and works
  on CPU (~1–4 min/model) until the GPU driver is fixed — device is
  auto-detected at startup, no config.
- **MIT-licensed** — unlike Hunyuan3D-2 (non-commercial license), TripoSR can
  back a demo that is sold to stores.
- **Single-image only:** multi-view input is not supported by TripoSR. The
  backend returns a clear 422 for multi-view requests; the upload UI is
  unchanged. Multi-view is future work (requires a bigger model/GPU).

## Constraints & context

- Laptop: RTX 3050 Mobile (4GB VRAM), 15GB RAM, Debian 13. NVIDIA kernel
  module currently not installed + Secure Boot enabled → inference runs on CPU
  until the user installs the driver (steps in README); the server picks up
  CUDA automatically once `nvidia-smi` works.
- Zero external service dependencies. Model weights (~1.6GB) and the
  background-removal model (~170MB) download from Hugging Face on first run
  and are cached locally; both are public, no token needed.
- Single developer; demo reliability during live pitches matters more than
  production hardening.

## Architecture (two-tier, unchanged shape)

```
React (Vite + TS)  ── HTTP (localhost) ──►  FastAPI server (Python)
  upload, toggle,                            uvicorn on :8000
  progress, viewer,                          + TripoSR engine (CUDA or CPU)
  product-page mock                          + backend/outputs/ (GLB storage)
```

The frontend is untouched by the pivot: it already reads `VITE_API_BASE_URL`
(default `http://localhost:8000`) and speaks the same API contract.

## Frontend (unchanged from v1)

Stack: Vite, React, TypeScript, `<model-viewer>`. Components: UploadPanel
(1–4 images + view tags + fast/high toggle), GenerationProgress (staged,
honest labels), ViewerPanel (orbit/zoom/AR + GLB download), ProductPageMock,
mock mode via `VITE_MOCK_API=1`.

Note: the UI still allows tagging 2–4 views; submitting multi-view surfaces
the backend's "not supported locally" error in the progress panel. Acceptable
for v2; revisit if multi-view returns.

## Backend (local FastAPI server)

- **Endpoints (same contract as v1):**
  - `POST /generate` — multipart images + `quality` (+ view tags) →
    `{ job_id }`. Multi-view → 422 `{"detail": {"code": "multiview_unsupported",
    "message": ...}}`. Other validation errors keep their v1 codes.
  - `GET /status/{job_id}` — `{ state: running|done|error, stage, detail }`.
  - `GET /model/{job_id}.glb` — the finished asset from `backend/outputs/`.
- **Job model:** in-process queue, one worker thread (the machine has one
  GPU/CPU budget); job ids `loc-<uuid hex>`; stages: `queued`,
  `preprocessing`, `generating shape`, `exporting` (reuses v1 stage strings so
  frontend labels work; no texture-painting stage — TripoSR outputs
  vertex-colored meshes).
- **Engine:** TripoSR vendored from its GitHub repo into `backend/vendor/`;
  weights from `stabilityai/TripoSR` via huggingface_hub cache. Device:
  `cuda` if available else `cpu`. Quality toggle: `fast` → marching-cubes
  resolution 128; `high` → 256.
- **Reused from v1:** `validation.py` (image count/type/size/view rules) and
  its tests, the FastAPI error contract, CORS for localhost dev origins.
- **Removed:** all cloud-provider code (app definition, GPU functions, image
  builds, weight baking), the Hunyuan3D routing table, and the cloud CLI
  dependency.

## Error handling

Unchanged philosophy: client-side validation mirrors backend limits; backend
returns structured `{code, message}` errors; the worker wraps generation in
try/except and reports the failed stage; the progress panel shows errors in
plain language with Retry.

## Testing

- Backend: validation tests unchanged; API tests run against the FastAPI app
  with the engine stubbed (no model download in CI); one manual smoke
  generation per quality level with the user's real product photos.
- Frontend: unchanged (29 tests).
- E2E: manual — browser upload → progress → viewer → storefront tab, on CPU
  now and re-verified when the GPU driver is fixed.

## GPU driver enablement (user-run, documented in README)

Debian 13 + Secure Boot: install `nvidia-driver` + DKMS, then either enroll
the DKMS MOK key (`mokutil --import`, reboot, enroll) or disable Secure Boot
in firmware. Until then the server runs on CPU automatically.

## Development tooling: external services & auth

Any tool that requires an external account, credential, or interactive login
requires: (1) user approval before setup, (2) setup only after approval,
(3) interactive logins run by the user. v2 needs none — inference is fully
local and model downloads are anonymous.

## Out of scope (v2)

Multi-view reconstruction, texture-atlas baking (vertex colors only), user
accounts, billing, rate limiting, hosted deployment, cloud inference of any
kind.

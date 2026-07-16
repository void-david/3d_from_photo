# Photo-to-3D Ecommerce Demo — Design Spec

**Date:** 2026-07-16
**Status:** Approved pending user review

## Purpose

A sales demo for jewelry, clothing, and general ecommerce stores: upload product
photos, generate an interactive 3D asset, and show it embedded in a mock product
page — "this is what your customers would see." Built to demo locally first and
deploy to a public URL later without rework.

## Constraints & context

- User's laptop GPU (RTX 3050 Mobile, 4GB) is unusable for inference (driver /
  Secure Boot issues) — all inference runs on serverless cloud GPUs.
- Cost must stay within hobby scale; Modal's ~$30/mo free credits should cover
  demo usage (~100–300 fast or 30–80 high-quality generations).
- Single developer; demo reliability during live pitches matters more than
  production hardening.

## Architecture (Option A — two-tier)

```
React (Vite + TS)  ── HTTPS ──►  Modal app (Python)
  upload, toggle,                 FastAPI endpoints
  progress, viewer,               + GPU functions (Hunyuan3D-2)
  product-page mock               + Modal Volume (GLB storage)
```

No separate backend server. The Modal app *is* the backend: FastAPI endpoints
and GPU functions live in one deployable Python app. The frontend reads the API
base URL from an env variable (`VITE_API_BASE_URL`), so local demos and a
hosted deployment use the same build.

## Frontend

Stack: Vite, React, TypeScript, `<model-viewer>` web component (orbit, zoom,
auto-rotate, AR on phones), no three.js hand-rolling in v1.

Components:

- **UploadPanel** — drag-and-drop, 1–4 images (JPEG/PNG/WebP, ≤10MB each).
  - 1 image → single-image model path.
  - 2–4 images → user tags each photo's angle (front / back / left / right);
    routed to the multi-view model variant.
- **Speed/Quality toggle** — `fast` | `high`, sent as a request field.
- **GenerationProgress** — polls `GET /status/{job_id}` every 2s; shows honest
  stages: queued → GPU starting (cold start, ~30–60s on first run) →
  generating shape → painting texture → done. Errors render in plain language
  with a Retry button.
- **ViewerPanel** — `<model-viewer>` displaying the GLB; download button.
- **ProductPageMock** — polished fake store page (title, price, add-to-cart)
  with the 3D viewer in the product-image slot. Jewelry-themed default.
- **API client module** — single place for base URL, submit/poll/fetch calls.
- **Mock mode** — `VITE_MOCK_API=1` serves a bundled sample GLB with simulated
  stage progression, for UI development and credit-free rehearsals.

## Backend (Modal app)

- **Endpoints:**
  - `POST /generate` — multipart images + `quality` + optional view tags →
    `{ job_id }`. Validates count/type/size; returns structured 4xx on bad input.
  - `GET /status/{job_id}` — `{ state: queued|running|done|error, stage, detail }`.
  - `GET /model/{job_id}.glb` — the finished asset from the Modal Volume.
- **GPU functions:** two variants sharing common code:
  - `fast`: Hunyuan3D-2 mini/turbo variant, reduced steps, quick texture pass;
    A10G; target ~20–40s warm.
  - `high`: full Hunyuan3D-2 shape + full texture-painting stage; A100/L40S;
    target ~90–150s warm.
  - Multi-view requests use the Hunyuan3D-2 multi-view checkpoint. Quality
    toggle still applies via inference steps and texture-stage depth; if no
    lightweight multi-view variant exists, `fast` multi-view runs the standard
    multi-view checkpoint with reduced steps (slower than single-image fast —
    the UI notes this).
- Model weights are baked into the Modal image at build time (no download at
  cold start). Outputs written to a Modal Volume keyed by job id.
- Job tracking via Modal `spawn` + function-call polling — no database.
- CORS allows localhost dev origins plus the future hosted domain (env-configured).

## Error handling

- Client-side: file type/size/count validation before upload.
- Backend: structured error responses (invalid image, generation failure,
  timeout); GPU functions wrap inference in try/except and report the stage
  that failed.
- Frontend: progress panel distinguishes cold start from failure (no silent
  hangs during a pitch); all errors offer Retry.

## Testing

- Backend: unit tests for request validation and quality/view routing (run
  locally, no GPU); one manual smoke-test generation per variant after deploy.
- Frontend: component tests for upload validation and polling state machine
  against mock mode.
- E2E: manual — one fast and one high generation, single and multi-view,
  verified in viewer and product-page mock.

## Development tooling: MCP servers & external service auth

Development may involve setting up MCP servers (e.g., for Modal, Hugging Face,
or other services that aid the workflow). The AI agent must not set these up
unilaterally: for each MCP server or external-service credential it must

1. **Ask the user for approval first**, explaining what the server/tool is for
   and why it's needed.
2. **Set it up only after approval**, following the service's documented steps.
3. **Hand interactive logins to the user** — auth flows that need a browser or
   account credentials (e.g., `modal token new`, `hf auth login`) are run by
   the user, with the agent providing the exact command and verifying success
   afterward.

The same applies to non-MCP credentials the project needs (Modal API token,
Hugging Face token for gated model downloads).

## Out of scope (v1)

User accounts, persistence beyond the Volume, billing, rate limiting, custom
three.js effects, non-GLB export formats, local GPU inference.

## Later phases (noted, not designed)

Hosted frontend (static hosting; API URL swap only), gallery of pre-generated
examples as a demo fallback, per-store theming of the product-page mock.

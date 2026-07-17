# Photo → 3D ecommerce demo

Turns product photos into interactive 3D assets — fully locally (TripoSR,
MIT-licensed) — and shows them in a mock store product page. Design docs live
in `docs/superpowers/`.

## Quick start — running the app

The app is two processes: the **inference backend** (Python, port 8000) and
the **web frontend** (Vite dev server, port 5173). Run each in its own
terminal.

**Terminal 1 — backend:**

    cd backend
    ./run_local.sh

Wait for `Uvicorn running on http://127.0.0.1:8000`. Leave it running.

**Terminal 2 — frontend:**

    cd frontend
    npm run dev

Open http://localhost:5173, drop in a product photo, pick Fast preview or
High quality, and press *Generate 3D model*. When it finishes, orbit/zoom the
model, download the GLB, or open the **Store preview** tab to see it embedded
in a mock product page.

What to expect:

- **The very first generation is slow**: it downloads the TripoSR weights
  (~1.6GB) and a background-removal model (~170MB) during the "generating
  shape" / "preparing" stages. Both are cached afterwards.
- **On CPU** (no NVIDIA driver active) a generation takes ~1–4 minutes.
  With a working GPU it drops to seconds — see "Enabling the GPU" below.
- **One photo per generation.** Multi-view input is not supported by the
  local model; the app shows a clear error if you submit 2+ photos.

## First-time setup (once)

Backend (Python 3.11+):

    cd backend
    python3 -m venv .venv
    .venv/bin/pip install -r requirements-dev.txt
    .venv/bin/pip install "torch>=2.6" --index-url https://download.pytorch.org/whl/cu126
    .venv/bin/pip install -r requirements-local.txt
    git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR vendor/TripoSR

(The cu126 torch wheel matches the 560-series NVIDIA userspace on this
machine and also runs fine on pure CPU.)

Frontend (Node 20+):

    cd frontend
    npm install

## Getting good 3D results

Single-photo reconstruction lives and dies by the input. Photograph at a
**¾ angle** (slightly raised, diagonal — straight-on shots flatten the
result), fill the frame, and use a plain, contrasting background with even
lighting. Chunky, matte products (shoes, bags, watches, ceramics)
reconstruct best; thin or mirror-shiny items (rings, fine jewelry) are the
hardest for any single-photo model — pick demo products accordingly. The
same tips appear in the app's upload panel.

## Demo without any backend (mock mode)

    cd frontend
    VITE_MOCK_API=1 npm run dev

The UI runs the full flow (upload → staged progress → 3D viewer → store
preview) against a bundled sample model — useful for rehearsing a pitch or
working on the UI with zero setup and no waiting.

## Tests

    cd backend && .venv/bin/pytest      # no GPU or downloads needed
    cd frontend && npm test
    cd frontend && npx tsc -b           # type check

## Enabling the GPU (Debian 13 + Secure Boot)

The backend auto-detects CUDA at startup — no configuration. To make it
available (RTX 3050 Mobile):

    sudo apt install nvidia-driver nvidia-kernel-dkms

Then either disable Secure Boot in firmware, or enroll the DKMS signing key:

    sudo mokutil --import /var/lib/dkms/mok.pub   # choose a one-time password
    # reboot -> MOK Manager appears -> Enroll MOK -> enter that password

Verify with `nvidia-smi`, then restart `./run_local.sh` — generations move to
the GPU automatically.

## Troubleshooting

- **"No module named 'rembg'" (or similar) in the progress panel** — the
  backend's inference deps aren't installed; rerun the two `pip install`
  lines from First-time setup. No server restart needed.
- **Frontend can't reach the backend / instant network error** — make sure
  Terminal 1 shows the Uvicorn line and nothing else is using port 8000. The
  frontend talks to `http://localhost:8000` by default; override with
  `VITE_API_BASE_URL` in `frontend/.env.local` if you move it.
- **Generation fails immediately with a torchmcubes/CUDA build error during
  setup** — you don't need to build `torchmcubes`; the project uses the
  `PyMCubes` wheel via a shim. Just install from `requirements-local.txt`
  as written.
- **Backend errors show a short message only** — the full traceback is in
  Terminal 1's output (the server logs every failed job).

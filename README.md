# Photo → 3D ecommerce demo

Turns product photos into interactive 3D assets — fully locally (TripoSR,
MIT-licensed) — and shows them in a mock store product page. Spec and plans in
`docs/superpowers/`.

## Run the backend (local inference)

    cd backend
    python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
    .venv/bin/pip install "torch>=2.6" --index-url https://download.pytorch.org/whl/cu126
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

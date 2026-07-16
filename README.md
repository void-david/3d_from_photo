# Photo → 3D ecommerce demo

Turns product photos into interactive 3D assets (Hunyuan3D-2 on Modal serverless
GPUs) and shows them in a mock store product page. Spec and plan in `docs/superpowers/`.

## Run the frontend

    cd frontend
    npm install
    npm run dev                      # real backend (needs .env.local, see below)
    VITE_MOCK_API=1 npm run dev      # UI demo without GPU credits

`.env.local`: `VITE_API_BASE_URL=https://void-david--photo-to-3d-api.modal.run` — see `backend/DEPLOYMENT.md`.

## Backend

    cd backend
    python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
    .venv/bin/pytest                     # unit tests (no GPU needed)
    .venv/bin/modal deploy modal_app.py  # deploy (needs `modal token new` once)

## Usage

1 photo → single-image model. 2–4 photos tagged front/back/left/right → multi-view
model. Toggle Fast preview vs High quality per generation.

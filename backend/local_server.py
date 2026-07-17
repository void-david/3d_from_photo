"""Local photo-to-3D API: FastAPI + one worker thread running TripoSR."""
from __future__ import annotations

import logging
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

logger = logging.getLogger("photo-to-3d")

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
            logger.exception("job %s failed", job_id)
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

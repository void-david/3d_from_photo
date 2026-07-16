"""Modal app: FastAPI endpoints + Hunyuan3D-2 GPU functions in one deployable unit."""
from __future__ import annotations

import os
import re
from dataclasses import asdict
from pathlib import Path

import modal
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from modal import FunctionCall

from routing import model_config
from validation import ImageInput, ValidationError, validate_request
from weights import download_weights

app = modal.App("photo-to-3d")

OUTPUTS_DIR = "/outputs"
volume = modal.Volume.from_name("photo-to-3d-outputs", create_if_missing=True)
stages = modal.Dict.from_name("photo-to-3d-stages", create_if_missing=True)

CUDA_ARCHES = "8.0;8.6;8.9;9.0"

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "clang", "libgl1", "libglib2.0-0", "libgomp1", "libegl1")
    # torch >= 2.6 required: transformers refuses torch.load of the paint
    # model's pickle .bin on older torch (CVE-2025-32434 gate).
    .pip_install("torch==2.6.0", "torchvision==0.21.0")
    .pip_install("huggingface_hub[hf_transfer]", "fastapi[standard]", "wheel", "ninja", "setuptools")
    .run_commands(
        "git clone --depth 1 https://github.com/Tencent/Hunyuan3D-2 /opt/hunyuan3d",
        "pip install -r /opt/hunyuan3d/requirements.txt",
        "pip install -e /opt/hunyuan3d",
        f"cd /opt/hunyuan3d/hy3dgen/texgen/custom_rasterizer"
        f" && TORCH_CUDA_ARCH_LIST='{CUDA_ARCHES}' pip install --no-build-isolation .",
        f"cd /opt/hunyuan3d/hy3dgen/texgen/differentiable_renderer"
        f" && TORCH_CUDA_ARCH_LIST='{CUDA_ARCHES}' pip install --no-build-isolation .",
        # hy3dgen targets an older diffusers; current diffusers refuses to load
        # the local hunyuanpaint custom pipeline without trust_remote_code=True.
        "sed -i 's|custom_pipeline=custom_pipeline_path, torch_dtype=torch.float16)"
        "|custom_pipeline=custom_pipeline_path, torch_dtype=torch.float16, trust_remote_code=True)|'"
        " /opt/hunyuan3d/hy3dgen/texgen/utils/multiview_utils.py",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .run_function(download_weights, timeout=3600)
    .add_local_python_source("generation", "routing", "validation", "weights")
)

web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi[standard]")
    .add_local_python_source("routing", "validation", "weights")
)

# Must absorb a Modal preemption mid-run: the input timer keeps counting while
# the replacement container cold-starts, so budget two full attempts.
GPU_TIMEOUT = 1800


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


@app.function(
    image=gpu_image,
    gpu="A10G",
    volumes={OUTPUTS_DIR: volume},
    timeout=GPU_TIMEOUT,
    scaledown_window=600,  # stay warm 10 min so back-to-back demo runs skip the cold start
)
def generate_fast(images: dict, cfg: dict) -> dict:
    return _run_job(images, cfg)


# A10G instead of the spec's L40S: user opted to stay card-free on Modal, and
# L40S requires a payment method. 24GB may OOM on full shape+texture; revisit
# if a payment method is added.
@app.function(
    image=gpu_image,
    gpu="A10G",
    volumes={OUTPUTS_DIR: volume},
    timeout=GPU_TIMEOUT,
    scaledown_window=600,  # stay warm 10 min so back-to-back demo runs skip the cold start
)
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

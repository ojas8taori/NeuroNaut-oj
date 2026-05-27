from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .parser.pipeline import run_pipeline
from .utils.demo_model import build_demo_model
from .utils.model_loader import load_model_from_bytes

app = FastAPI(title="NeuroNaut API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def parse_shape(shape_text: Optional[str]) -> Optional[Tuple[int, ...]]:
    if not shape_text:
        return None
    cleaned = shape_text.replace("x", ",").replace(" ", "")
    parts = [part for part in cleaned.split(",") if part]
    if not parts:
        return None
    try:
        dims = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="input_shape must be integers") from exc
    if any(dim <= 0 for dim in dims):
        raise HTTPException(status_code=400, detail="input_shape must be positive")
    return dims


def build_example_inputs(shape: Optional[Tuple[int, ...]]) -> Optional[Tuple[torch.Tensor, ...]]:
    if not shape:
        return None
    return (torch.randn(*shape),)


@app.post("/api/upload")
async def upload_model(
    file: UploadFile = File(...),
    input_shape: Optional[str] = Form(None),
) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload")

    model = load_model_from_bytes(raw)
    example_inputs = build_example_inputs(parse_shape(input_shape))

    try:
        graph = run_pipeline(model, example_inputs)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Graph extraction failed: {exc}") from exc

    return JSONResponse(graph.model_dump())


@app.get("/api/demo")
async def demo_graph() -> JSONResponse:
    model, example_inputs = build_demo_model()
    graph = run_pipeline(model, example_inputs)
    return JSONResponse(graph.model_dump())


BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"

if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

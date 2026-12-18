"""FastAPI service (section 9).

    FVS_INDEX_DIR=artifacts/e5_rerank/index FVS_CHECKPOINT=artifacts/e4_lora_triplet_hard/model.pt \
        uvicorn service.api:app --port 8000

Configuration (env vars):
    FVS_INDEX_DIR         index directory written by ``src.index`` (required)
    FVS_CHECKPOINT        fine-tuned checkpoint; or
    FVS_BACKBONE          zero-shot backbone name (e.g. dinov2_vitb14) when no checkpoint
    FVS_RERANK_WEIGHTS    JSON file with re-rank weights (optional)
    FVS_DATA_ROOT         folder that catalogue ``image_path`` values are relative to
    FVS_MAX_UPLOAD_MB     upload limit, default 8
    FVS_TOP_N             images retrieved before grouping/re-ranking, default 50
    FVS_DEVICE            cpu | cuda (default: auto)
"""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from src import __version__

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_TOP_K = 50


def engine_from_env():
    from src.search import SearchEngine

    index_dir = os.environ.get("FVS_INDEX_DIR")
    if not index_dir:
        raise RuntimeError("Set FVS_INDEX_DIR to an index directory built by `python -m src.index`")
    if os.environ.get("FVS_CHECKPOINT"):
        spec = {"checkpoint": os.environ["FVS_CHECKPOINT"]}
    else:
        spec = {"backbone": os.environ.get("FVS_BACKBONE", "dinov2_vitb14"), "pretrained": True}
    return SearchEngine.from_paths(index_dir, spec, os.environ.get("FVS_RERANK_WEIGHTS"),
                                   top_n=int(os.environ.get("FVS_TOP_N", 50)), device=os.environ.get("FVS_DEVICE"))


def load_upload(data: bytes, max_bytes: int) -> Image.Image:
    """Validate and decode an uploaded image; raises HTTPException with a 4xx code."""
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > max_bytes:
        raise HTTPException(413, f"Image larger than {max_bytes // (1024 * 1024)} MB")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            probe.verify()  # catches truncated / corrupt files
        if fmt not in ALLOWED_FORMATS:
            raise HTTPException(415, f"Unsupported image format {fmt}; use JPEG, PNG or WebP")
        img = Image.open(io.BytesIO(data))
        img.load()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(400, f"Could not decode image: {exc}") from exc
    img = ImageOps.exif_transpose(img)  # phone photos: apply EXIF orientation
    return img.convert("RGB")


def create_app(engine=None, data_root: str | Path | None = None, max_upload_mb: float | None = None) -> FastAPI:
    max_bytes = int((max_upload_mb or float(os.environ.get("FVS_MAX_UPLOAD_MB", 8))) * 1024 * 1024)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.engine is None:
            app.state.engine = engine_from_env()
        yield

    app = FastAPI(title="Furniture Visual Search", version=__version__, lifespan=lifespan)
    app.state.engine = engine

    root = data_root or os.environ.get("FVS_DATA_ROOT")
    if root and Path(root).exists():
        app.mount("/static/catalogue", StaticFiles(directory=root), name="catalogue")

    @app.get("/health")
    def health(request: Request):
        eng = request.app.state.engine
        return {
            "status": "ok",
            "service_version": __version__,
            "model_version": eng.version,
            "index_version": eng.index.version,
            "index_size": {"vectors": len(eng.index), "products": int(eng.index.meta["product_id"].nunique())},
            "rerank_weights": eng.weights.to_dict(),
        }

    @app.get("/filters")
    def filters(request: Request):
        meta = request.app.state.engine.index.meta
        values = lambda c: sorted(v for v in meta[c].unique() if v)  # noqa: E731
        return {"category": values("category"), "color": values("color"), "material": values("material")}

    @app.post("/search")
    async def search(
        request: Request,
        image: UploadFile = File(...),
        top_k: int = Form(10),
        category: str | None = Form(None),
        color: str | None = Form(None),
        material: str | None = Form(None),
    ):
        if not 1 <= top_k <= MAX_TOP_K:
            raise HTTPException(422, f"top_k must be between 1 and {MAX_TOP_K}")
        data = await image.read(max_bytes + 1)
        img = load_upload(data, max_bytes)
        eng = request.app.state.engine
        return eng.search(img, top_k=top_k, category=category or None, color=color or None,
                          material=material or None)

    return app


app = create_app()

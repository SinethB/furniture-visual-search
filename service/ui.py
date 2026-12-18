"""Gradio demo UI (section 10): upload or pick a sample, filter, see results.

Talks to the FastAPI service over HTTP, so the API stays the single source of truth:

    FVS_API_URL=http://localhost:8000 python -m service.ui
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import requests
from PIL import Image

API_URL = os.environ.get("FVS_API_URL", "http://localhost:8000").rstrip("/")
SAMPLES_DIR = Path(os.environ.get("FVS_SAMPLES_DIR", "data/synthetic/queries"))


def _get(path: str) -> dict:
    r = requests.get(f"{API_URL}{path}", timeout=10)
    r.raise_for_status()
    return r.json()


def run_search(image: Image.Image | None, top_k: int, category: str, color: str):
    if image is None:
        return [], "Upload an image or pick a sample."
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=92)
    data = {"top_k": int(top_k)}
    if category and category != "any":
        data["category"] = category
    if color and color != "any":
        data["color"] = color
    r = requests.post(f"{API_URL}/search", files={"image": ("query.jpg", buf.getvalue(), "image/jpeg")},
                      data=data, timeout=60)
    if r.status_code != 200:
        return [], f"Error {r.status_code}: {r.text}"
    body = r.json()
    gallery = []
    for res in body["results"]:
        img = Image.open(io.BytesIO(requests.get(f"{API_URL}{res['image_url']}", timeout=10).content))
        caption = (f"{res['score']:.3f} · {res['category']} · {res['color'] or '?'} · "
                   f"{res['material'] or '?'} · {res['product_id']}")
        gallery.append((img, caption))
    info = f"model `{body.get('model_version', '?')}` · {body['latency_ms']} ms · query `{body['query_id']}`"
    return gallery, info


def build_ui():
    import gradio as gr

    try:
        health = _get("/health")
        options = _get("/filters")
    except requests.RequestException as exc:  # API down: still render, show the error
        health, options = {"model_version": f"API unreachable ({exc.__class__.__name__})"}, {}
    samples = sorted(str(p) for p in SAMPLES_DIR.glob("*.jpg"))[:8] if SAMPLES_DIR.exists() else []

    with gr.Blocks(title="Furniture Visual Search") as demo:
        gr.Markdown("# Furniture Visual Search\nUpload a photo of a piece of furniture to find similar products.")
        with gr.Row():
            with gr.Column(scale=1):
                query = gr.Image(type="pil", label="Query photo", sources=["upload", "clipboard"])
                if samples:
                    gr.Examples(samples, inputs=query, label="Sample queries")
                category = gr.Dropdown(["any"] + options.get("category", []), value="any", label="Category")
                color = gr.Dropdown(["any"] + options.get("color", []), value="any", label="Color")
                top_k = gr.Slider(1, 30, value=10, step=1, label="Results")
                button = gr.Button("Search", variant="primary")
                gr.Markdown(f"**Model:** `{health.get('model_version')}` · "
                            f"**Index:** {health.get('index_size', {}).get('products', '?')} products")
                info = gr.Markdown()
            with gr.Column(scale=2):
                results = gr.Gallery(label="Results", columns=4, height="auto")
        button.click(run_search, [query, top_k, category, color], [results, info])
        query.upload(run_search, [query, top_k, category, color], [results, info])
    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))

# Furniture Visual Search

Upload a photo of a piece of furniture and get the most visually similar catalogue products, with
similarity scores and metadata. This repo implements the technical design in
*Furniture Visual Search: Technical Documentation (draft v0.1)*:

- **Embeddings:** DINOv2 ViT-B/14 or CLIP ViT-B/16, fine-tuned with LoRA plus a 256-d projection head, using metric learning (triplet with semi-hard/hard mining, or supervised contrastive).
- **Retrieval:** FAISS inner-product index over every catalogue image, grouped to products (each product keeps its best image score).
- **Re-ranking:** a weighted blend of visual similarity, dominant-colour match, material and category, with weights tuned on validation.
- **Evaluation:** recall@1/5/10, mAP@10, category precision@10, p50/p95 latency, the E0–E5 ablation table and failure buckets with a contact sheet.
- **Serving:** FastAPI (`POST /search`, `GET /health`, `GET /filters`), a Gradio UI and one Docker image.

Everything also runs **fully offline on a generated synthetic catalogue**, so the whole pipeline can be checked on a laptop CPU before spending GPU time on ABO.

## Quick start (synthetic, CPU, ~15 min)

```bash
pip install -r requirements.txt
make test             # 31 tests: data, losses, LoRA wiring, index, re-rank, API, end-to-end
make demo-synthetic   # data -> train E2–E4 -> eval E0–E5 -> reports/ablation_synthetic.md -> index
make serve-synthetic  # API on :8000
make ui               # Gradio on :7860 (second terminal)
```

```bash
curl -F image=@data/synthetic/queries/SYN00001_q0.jpg -F top_k=5 localhost:8000/search
```

### Synthetic results (toy CNN from scratch, 216 test queries)

| ID | Configuration | R@1 | R@5 | R@10 | mAP@10 | Cat. P@10 |
|---|---|---|---|---|---|---|
| E0 | Untrained (zero-shot stand-in) | 0.023 | 0.120 | 0.148 | 0.026 | 0.255 |
| E2 | Triplet loss | 0.199 | 0.556 | 0.773 | 0.184 | 0.693 |
| E3 | Supervised contrastive | **0.380** | **0.843** | **0.949** | **0.399** | 0.660 |
| E4 | Triplet + hard negative mining | 0.250 | 0.736 | 0.861 | 0.288 | 0.644 |
| E5 | E4 + attribute re-ranking | 0.259 | 0.768 | 0.889 | 0.288 | 0.648 |

The synthetic numbers only show that the pipeline works end to end; they say nothing about ABO. Full table with
latency and failure buckets: [`reports/ablation_synthetic.md`](reports/ablation_synthetic.md); failure contact sheet:
[`reports/failures_synthetic_e5.jpg`](reports/failures_synthetic_e5.jpg) (query | ground truth | top-3).

## Real data: Amazon Berkeley Objects

```bash
make abo    # = scripts/run_abo.sh
```

1. `src.data.prepare --download` downloads ABO listings (~80 MB) and small images (~3 GB). It keeps furniture product types (`src/attributes.py`), normalises colour and material, drops rare categories and products with fewer than 2 views, then samples about 10k products.
2. It splits **by product** 70/10/20, stratified by category, and asserts there is no leakage.
3. It builds the query set from val/test products. Real photos come first, from an optional `lifestyle_queries.csv` (`product_id,image_path`) that you can use for hand-collected phone photos. Otherwise it augments a catalogue view (crop, background swap, clutter, perspective, rotation, colour jitter, blur, JPEG). The source image is excluded from the gallery during evaluation.
4. It trains E2–E4 (LoRA r=16 on attention q/v, P=32×K=4, AdamW 1e-4, cosine with warmup, bf16, early stopping on val recall@5), evaluates E0–E5 and writes `reports/ablation.md`.

LoRA keeps VRAM low enough for a free Colab or Kaggle T4. `configs/e4b_last_blocks.yaml` is the "fine-tune the last 2 blocks" ablation.
Point `configs/e5_rerank.yaml` at whichever of E2–E4 wins.

> ABO is CC BY-NC 4.0. Check the licence before publishing images or a public demo.

## Layout

```
configs/            experiment configs (E0–E5, E4b) + synthetic/ variants; `extends:` inheritance, `--set a.b=c` overrides
src/data/           abo.py (download/parse), splits.py, augment.py, queries.py, synthetic.py, datasets.py (PK sampler), prepare.py
src/models/         backbone.py (DINOv2/CLIP/toy, head, LoRA, checkpoints), losses.py, embedder.py
src/train.py        training entry point
src/index.py        embedding extraction + FAISS build (flat or HNSW), attribute centroids, manifest
src/rerank.py       dominant colour (Lab, border-estimated background), centroid classifier, score blend
src/search.py       online pipeline shared by API, UI and eval
src/eval.py         metrics, weight tuning, error analysis, ablation report
service/api.py      FastAPI    service/ui.py   Gradio
tests/              pytest suite (offline, CPU)
```

## API

`POST /search` takes a multipart form with `image` (JPEG/PNG/WebP, 8 MB max) and optional `top_k` (1–50, default 10), `category`, `color` and `material`
(the attribute fields are hard filters).

```json
{"query_id": "a9155f553c11", "latency_ms": 6.1, "model_version": "syn_e4_triplet_hard-ep5",
 "results": [{"product_id": "SYN00176", "score": 0.7838, "visual_similarity": 0.7749, "category": "table",
              "color": "grey", "material": "wood", "name": "...", "image_url": "/static/catalogue/images/SYN00176_0.jpg"}]}
```

`GET /health` returns status, model version, index version and index size. Errors: 400 for an empty or corrupt file, 413 if it is too large, 415 for an unsupported format, 422 for a bad `top_k`.
EXIF orientation is applied on load.

Configuration is through environment variables: `FVS_INDEX_DIR`, `FVS_CHECKPOINT` (or `FVS_BACKBONE` for zero-shot), `FVS_RERANK_WEIGHTS`,
`FVS_DATA_ROOT`, `FVS_MAX_UPLOAD_MB`, `FVS_TOP_N`, `FVS_DEVICE`.

## Docker

```bash
docker build -t furniture-visual-search \
  --build-arg INDEX_DIR=artifacts/syn_index \
  --build-arg CHECKPOINT=artifacts/syn_e4_triplet_hard/model.pt \
  --build-arg DATA_DIR=data/synthetic .
docker run -p 8000:8000 -p 7860:7860 furniture-visual-search
```

This is a CPU-only torch image that runs the API and the UI. It is ready for Hugging Face Spaces (port 7860).

## Design notes and deviations

- **Hard-mining collapse:** pure batch-hard mining collapsed every embedding to one point (the loss stuck at the margin). E4 therefore uses `mixed` mining, which is semi-hard plus a 0.25-weighted batch-hard term, and the hard term only starts after `hard_warmup_epochs`.
- **mAP@10** is image-level, where every gallery image of the correct product counts as relevant. Product-level MRR@10 is also reported.
- **Material/category signals:** with no user filter, these come from a nearest-centroid classifier on the query embedding. The centroids are computed at index time, so no extra training is needed. If tuning finds no gain, the weights stay at 0 and attributes act only as filters (section 7).
- **Not tested here:** the pretrained DINOv2/CLIP weights and the ABO download. The sandbox this was built in had no access to Hugging Face or ABO. The LoRA wiring is tested on tiny randomly initialised DINOv2/CLIP architectures.

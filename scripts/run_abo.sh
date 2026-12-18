#!/usr/bin/env bash
# Full pipeline on Amazon Berkeley Objects. Needs a GPU for training (Colab/Kaggle T4 is enough with LoRA).
set -euo pipefail
cd "$(dirname "$0")/.."

python -m src.data.prepare --config configs/data_abo.yaml --download
for exp in e2_lora_triplet e3_lora_supcon e4_lora_triplet_hard; do
  python -m src.train --config configs/$exp.yaml
done
for exp in e0_clip_zeroshot e1_dinov2_zeroshot e2_lora_triplet e3_lora_supcon e4_lora_triplet_hard e5_rerank; do
  python -m src.eval --config configs/$exp.yaml
done
python -m src.eval --report "artifacts/e*/results.json" --out reports/ablation.md
python -m src.index --config configs/e5_rerank.yaml --set index.out_dir=artifacts/index
cp artifacts/e5_rerank/rerank_weights.json artifacts/index/rerank_weights.json

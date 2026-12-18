#!/usr/bin/env bash
# Full offline pipeline on the synthetic catalogue (CPU, no downloads, ~15 min):
# data -> train E2-E4 -> evaluate E0-E5 -> ablation report -> serving index.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m src.data.prepare --config configs/synthetic/base.yaml
for exp in e2_triplet e3_supcon e4_triplet_hard; do
  python -m src.train --config configs/synthetic/$exp.yaml
done
for exp in e0_untrained e2_triplet e3_supcon e4_triplet_hard e5_rerank; do
  python -m src.eval --config configs/synthetic/$exp.yaml
done
python -m src.eval --report "artifacts/syn_*/results.json" --out reports/ablation_synthetic.md
python -m src.index --config configs/synthetic/e5_rerank.yaml
cp artifacts/syn_e5_rerank/rerank_weights.json artifacts/syn_index/rerank_weights.json
echo "Serve with: make serve-synthetic"

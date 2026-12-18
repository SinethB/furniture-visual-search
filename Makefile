.PHONY: install test demo-synthetic serve-synthetic ui abo docker

install:
	pip install -r requirements.txt

test:
	python -m pytest -q

# Full offline pipeline on generated data (CPU, ~15 min)
demo-synthetic:
	bash scripts/run_synthetic_demo.sh

serve-synthetic:
	FVS_INDEX_DIR=artifacts/syn_index \
	FVS_CHECKPOINT=artifacts/syn_e4_triplet_hard/model.pt \
	FVS_RERANK_WEIGHTS=artifacts/syn_index/rerank_weights.json \
	FVS_DATA_ROOT=data/synthetic \
	uvicorn service.api:app --port 8000

ui:
	FVS_API_URL=http://localhost:8000 FVS_SAMPLES_DIR=data/synthetic/queries python -m service.ui

# Real dataset (GPU recommended for training)
abo:
	bash scripts/run_abo.sh

docker:
	docker build -t furniture-visual-search .

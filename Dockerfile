# Combined demo image: FastAPI on :8000 and Gradio UI on :7860 (Hugging Face Spaces port).
#
#   make index-synthetic   # or the ABO pipeline
#   docker build -t furniture-visual-search \
#     --build-arg INDEX_DIR=artifacts/syn_index \
#     --build-arg CHECKPOINT=artifacts/syn_e4_triplet_hard/model.pt \
#     --build-arg DATA_DIR=data/synthetic .
#   docker run -p 8000:8000 -p 7860:7860 furniture-visual-search
FROM python:3.12-slim

ARG INDEX_DIR=artifacts/syn_index
ARG CHECKPOINT=artifacts/syn_e4_triplet_hard/model.pt
ARG DATA_DIR=data/synthetic

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    FVS_INDEX_DIR=/app/model/index \
    FVS_CHECKPOINT=/app/model/model.pt \
    FVS_RERANK_WEIGHTS=/app/model/index/rerank_weights.json \
    FVS_DATA_ROOT=/app/catalogue \
    FVS_SAMPLES_DIR=/app/catalogue/queries \
    FVS_API_URL=http://127.0.0.1:8000 \
    HF_HOME=/app/.hf

WORKDIR /app
# CPU-only torch keeps the image small; inference is CPU by default (section 11).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
COPY requirements-service.txt .
RUN pip install -r requirements-service.txt

COPY src ./src
COPY service ./service
COPY ${INDEX_DIR} ./model/index
COPY ${CHECKPOINT} ./model/model.pt
# Only the catalogue images and sample queries are needed at serve time.
COPY ${DATA_DIR}/images ./catalogue/images
COPY ${DATA_DIR}/queries ./catalogue/queries
COPY scripts/start.sh ./start.sh

RUN useradd -m app && mkdir -p /app/.hf && chown -R app /app
USER app
EXPOSE 8000 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["./start.sh"]

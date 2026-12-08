# Serving image (API and worker share it; the command differs). No torch, no transformers.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    ARTIFACTS_DIR=/app/artifacts DATA_DIR=/data

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY core/ core/
COPY api/ api/
COPY worker/ worker/
# Model ships inside the image: an image tag pins an exact model version.
COPY artifacts/model.int8.onnx artifacts/tokenizer.json artifacts/labels.json artifacts/model_card.json artifacts/

RUN useradd --create-home app && mkdir -p /data && chown app /data
USER app
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "15"]

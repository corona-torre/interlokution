# syntax=docker/dockerfile:1
# CUDA 12 + cuDNN 9: required by faster-whisper (CTranslate2) and onnxruntime-gpu.
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv ffmpeg libsndfile1 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

WORKDIR /srv
COPY requirements.txt .
# The uv download cache persists between builds (BuildKit cache mount), so rebuilds do not re-download.
RUN --mount=type=cache,target=/root/.cache/uv uv venv /opt/venv --python /usr/bin/python3.12 \
    && uv pip install -r requirements.txt \
    # Kokoro on GPU: swap the CPU onnxruntime for the CUDA build (same API).
    # 1.26.0 is the last onnxruntime-gpu built for CUDA 12 (1.27+ needs CUDA 13),
    # which matches this image and faster-whisper's CTranslate2.
    && uv pip uninstall onnxruntime \
    && uv pip install "onnxruntime-gpu==1.26.0"

COPY app ./app

# Model caches live on the mounted volume, not in the image.
ENV HF_HOME=/models/hf \
    MODELS_DIR=/models \
    PROFILES_DIR=/profiles \
    ONNX_PROVIDER=CUDAExecutionProvider

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]

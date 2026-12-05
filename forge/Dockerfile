# syntax=docker/dockerfile:1
# Face forge (offline portrait generation with FLUX.1-schnell, Apache-2.0).
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV HF_HOME=/models/hf PYTHONUNBUFFERED=1
# pip download cache persists between builds (BuildKit cache mount).
RUN --mount=type=cache,target=/root/.cache/pip pip install "torch==2.5.1" "torchvision==0.20.1" "diffusers>=0.35" "transformers>=4.46,<5" accelerate bitsandbytes "gguf>=0.10" sentencepiece protobuf \
    fastapi "uvicorn[standard]" loguru huggingface_hub
WORKDIR /srv
COPY app /srv/app
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7870"]

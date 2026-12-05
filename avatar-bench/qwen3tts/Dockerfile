FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends sox libsox-dev ffmpeg git build-essential && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cu124
RUN pip install --no-cache-dir qwen-tts soundfile huggingface_hub
ENV HF_HOME=/models/hf
WORKDIR /work

# Natural voice service: Qwen3-TTS (Alibaba, Apache-2.0) with Interlokution's own acceleration
# (static KV caches + CUDA graphs, see fastqwen.py). One designed voice per avatar, same voice in
# Spanish and English.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 HF_HOME=/models/hf
# sox: audio I/O used by qwen-tts; build-essential: C compiler for torch.compile (Inductor/Triton).
RUN apt-get update && apt-get install -y --no-install-recommends sox libsox-dev ffmpeg build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install qwen-tts==0.1.1 soundfile fastapi "uvicorn[standard]" loguru
WORKDIR /app
COPY fastqwen.py server.py /app/
EXPOSE 7890
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7890"]

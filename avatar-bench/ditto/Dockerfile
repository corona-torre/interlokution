# syntax=docker/dockerfile:1
# Benchmark image for Ditto (antgroup/ditto-talkinghead, Apache-2.0).
# Not part of the call runtime: it only measures FPS / latency / VRAM on this GPU.
# Order: heavy, stable downloads first; things that change often last (a change re-runs every later step).
# pip/conda download caches persist between builds (BuildKit cache mounts).
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive HF_HOME=/models/hf
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git     && rm -rf /var/lib/apt/lists/*

# cuDNN 8 for TensorRT 8.6 in its own dir, so torch keeps its cuDNN 9.
RUN --mount=type=cache,target=/root/.cache/pip pip install --target /opt/cudnn8 nvidia-cudnn-cu12==8.9.7.29 --no-deps
# TensorRT is optional: if it fails, only the PyTorch path is benchmarked.
RUN --mount=type=cache,target=/root/.cache/pip pip install cuda-python==12.4.0 polygraphy tensorrt==8.6.1     || echo "TensorRT install failed: PyTorch path only"
RUN --mount=type=cache,target=/root/.cache/pip pip install librosa tqdm filetype imageio opencv-python-headless     scikit-image cython imageio-ffmpeg colored numpy==2.0.1 huggingface_hub mediapipe onnxruntime-gpu==1.20.2 einops

# Without apt (the Ubuntu mirror is very slow here): C compiler for the Cython module, and EGL/GLES for MediaPipe.
RUN --mount=type=cache,target=/opt/conda/pkgs conda install -y -q -c conda-forge gcc_linux-64 libegl libgl libgles     && ln -sf "$(ls /opt/conda/bin/x86_64-conda-linux-gnu-gcc)" /usr/local/bin/gcc
ENV LD_LIBRARY_PATH=/opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cublas/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:/opt/cudnn8/nvidia/cudnn/lib:/opt/conda/lib

RUN git clone --depth 1 https://github.com/antgroup/ditto-talkinghead /ditto
WORKDIR /ditto
# Pre-compile the Cython blend module so benchmark runs do not need to build it.
RUN python -c "import pyximport; pyximport.install(); import core.utils.blend.blend" || true
COPY bench.py /ditto/bench.py
CMD ["python", "bench.py"]

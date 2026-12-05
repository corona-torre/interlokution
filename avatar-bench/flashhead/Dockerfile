# syntax=docker/dockerfile:1
# Benchmark image for SoulX-FlashHead (Soul-AILab, Apache-2.0): diffusion-based talking head.
# Heavy, stable downloads first; caches persist between builds.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
ENV HF_HOME=/models/hf PYTHONUNBUFFERED=1
# ffmpeg + git from conda-forge (the Ubuntu apt mirror is very slow here)
RUN --mount=type=cache,target=/opt/conda/pkgs conda install -y -q -c conda-forge "ffmpeg>=6" git
RUN git clone --depth 1 https://github.com/Soul-AILab/SoulX-FlashHead /fh
WORKDIR /fh
# mediapipe 0.10.9 has no wheel for this image's Python 3.11: use the nearest available release.
RUN sed -i "s/^mediapipe==0.10.9/mediapipe>=0.10.30/; s/^gradio==.*//; s/^nvidia-nccl-cu12==.*//; s/^xfuser>=.*/xfuser==0.4.3/" requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt "huggingface_hub[cli]"
# Prebuilt FlashAttention wheel (building it from source takes an hour); try both C++ ABIs.
RUN --mount=type=cache,target=/root/.cache/pip \
    for abi in TRUE FALSE; do \
      pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.0.post2/flash_attn-2.8.0.post2+cu12torch2.7cxx11abi${abi}-cp311-cp311-linux_x86_64.whl" \
      && python -c "import flash_attn, torch; print('flash_attn OK', flash_attn.__version__)" && break; \
      pip uninstall -y flash_attn; \
    done; true
# C/C++ compiler for torch.compile (Inductor), from conda-forge.
RUN --mount=type=cache,target=/opt/conda/pkgs conda install -y -q -c conda-forge gcc_linux-64 gxx_linux-64     && ln -sf "$(ls /opt/conda/bin/x86_64-conda-linux-gnu-gcc)" /usr/local/bin/gcc     && ln -sf "$(ls /opt/conda/bin/x86_64-conda-linux-gnu-g++)" /usr/local/bin/g++
ENV CC=gcc CXX=g++
COPY bench.sh /fh/bench.sh
CMD ["bash", "/fh/bench.sh"]

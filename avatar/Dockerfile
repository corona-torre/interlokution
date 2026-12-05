# syntax=docker/dockerfile:1
# Live avatar service: SoulX-FlashHead Lite (Soul-AILab, Apache-2.0) streaming 25 fps over WebSocket.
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
RUN --mount=type=cache,target=/root/.cache/pip pip install fastapi "uvicorn[standard]" loguru
# Face restorer (GFPGAN v1.4, Apache-2.0). --no-deps: keep this image's torch/numpy untouched.
RUN --mount=type=cache,target=/root/.cache/pip     pip install --no-deps basicsr==1.4.2 facexlib==0.3.0 gfpgan==1.3.8     && pip install addict yapf lmdb filterpy numba     && sed -i 's/torchvision.transforms.functional_tensor/torchvision.transforms.functional/'        "$(python -c 'import site;print(site.getsitepackages()[0])')/basicsr/data/degradations.py"     && python -c "import gfpgan, facexlib"
COPY restore.py /fh/restore.py
COPY server.py /fh/server.py
EXPOSE 7880
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7880", "--ws-max-size", "33554432"]

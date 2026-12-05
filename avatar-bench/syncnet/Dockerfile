# syntax=docker/dockerfile:1
# SyncNet (joonson/syncnet_python, MIT): standard lip-sync metric (AV offset, LSE-D "min dist", LSE-C "confidence").
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
RUN --mount=type=cache,target=/opt/conda/pkgs conda install -y -q -c conda-forge ffmpeg git
RUN git clone --depth 1 https://github.com/joonson/syncnet_python /sn
WORKDIR /sn
RUN --mount=type=cache,target=/root/.cache/pip pip install scipy scenedetect==0.6.7.1 opencv-python-headless python_speech_features tqdm
RUN mkdir -p data detectors/s3fd/weights && python -c "import urllib.request as u; \
u.urlretrieve('https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model','data/syncnet_v2.model'); \
u.urlretrieve('https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/example.avi','data/example.avi')"
COPY score.sh /sn/score.sh
ENTRYPOINT ["bash", "/sn/score.sh"]

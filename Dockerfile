# Base image already ships torch==2.4.0 built for CUDA 12.4 (Hopper/H200 = sm_90).
# Installing the misotts package will NOT reinstall torch: its "torch==2.4.0" pin is
# satisfied by the preinstalled 2.4.0+cu124 wheel.
FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

# Pin the upstream MisoTTS commit for reproducible builds.
ARG MISOTTS_REF=cd7dde13dbfec33fd8321e6c34a43f86724a8bad

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    OMP_NUM_THREADS=8

# git: needed for the silentcipher git dependency. ffmpeg: mp3/opus/aac/flac encoding.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the model package (brings moshi, torchtune, torchao, silentcipher, ...).
RUN pip install "git+https://github.com/MisoLabsAI/MisoTTS.git@${MISOTTS_REF}"

# Server dependencies.
COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

COPY app /app/app
COPY scripts /app/scripts

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /models \
    && chown -R appuser:appuser /app /models
USER appuser

EXPOSE 8000

# One model per container. Scale with replicas, never with --workers.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

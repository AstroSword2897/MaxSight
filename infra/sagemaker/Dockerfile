# One image for SageMaker training, processing and serving, on Python 3.15.
# Build from the repository root:
#   docker build -f infra/sagemaker/Dockerfile -t maxsight .                              # GPU
#   docker build -f infra/sagemaker/Dockerfile --build-arg BACKEND=cpu -t maxsight:cpu .  # CPU
#
# The GPU build needs a host driver that supports CUDA 13. See docs/ops/python-3.15.md.

# python:3.15.3-slim-bookworm
FROM python@sha256:d774b04182cb28e408cc2857045ca7de23fcd4e813e901ea7c7038c0f43c8017

# The lock file to install: cu132 or cpu.
ARG BACKEND=cu132

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/maxsight \
    HF_HOME=/opt/pretrained/huggingface \
    TORCH_HOME=/opt/pretrained/torch

# Shared libraries that OpenCV loads.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/maxsight

COPY requirements-lock/${BACKEND}.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --only-binary :all: --require-hashes -r /tmp/requirements.txt

COPY ml ml
COPY app app
COPY configs configs
COPY schemas schemas
COPY docs/contracts docs/contracts
COPY infra/sagemaker/download_pretrained.py /tmp/download_pretrained.py
RUN python /tmp/download_pretrained.py

# Everything needed is in the image now, so jobs work in a private network.
ENV HF_HUB_OFFLINE=1

COPY infra/sagemaker/serve /usr/local/bin/serve

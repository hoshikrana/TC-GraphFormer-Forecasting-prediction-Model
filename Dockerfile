# TC-GraphFormer Production Reproducibility Container
# Multi-Modal Spatiotemporal Graph-Transformer for Tropical Cyclone Forecasting
# Hardware Target: NVIDIA CUDA 12.x / PyTorch 2.5+
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TZ=UTC

# System dependencies for scientific spatial and netCDF libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libnetcdf-dev \
    libhdf5-dev \
    make \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install Python requirements
COPY requirements.txt requirements-dev.txt pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -r requirements-dev.txt

# Copy repository source code and configs
COPY src/ ./src/
COPY configs/ ./configs/
COPY scripts/ ./scripts/
COPY Makefile ./

# Entrypoint default runs canonical validation reproduction
CMD ["make", "reproduce-val"]


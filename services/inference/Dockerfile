# TC-GraphFormer Lightweight Inference Service Dockerfile (CPU-Optimized)
FROM python:3.10-slim

# Prevent Python from writing .pyc files and buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8000

# Install system dependencies (build-essential for C extensions)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python requirements
COPY services/inference/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy minimal model architecture code and inference service
COPY src/models /app/src/models
COPY src/data /app/src/data
COPY services/inference /app/services/inference
COPY checkpoints/tcprimed_100gb_exp_s24/best_checkpoint.pt /app/checkpoints/tcprimed_100gb_exp_s24/best_checkpoint.pt

# Non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "services.inference.app_fastapi:app", "--host", "0.0.0.0", "--port", "8000"]


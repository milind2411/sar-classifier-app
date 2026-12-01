FROM python:3.11.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PORT=8000 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ORT_INTRA_OP_THREADS=1 \
    MAX_CONCURRENT_INFERENCE=1 \
    V3_PARALLEL_EXEC=0 \
    V3_PARALLEL_WORKERS=1 \
    V3_TTA_BATCH_SIZE=1 \
    V3_LITE_TTA_VIEWS=1 \
    LOW_MEMORY_MODE=1

WORKDIR /app

# Install libgomp1 for OpenMP support (used by XGBoost and ONNX Runtime)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root system user and group
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Copy slim production dependencies (excludes TensorFlow, Matplotlib, pytest, httpx)
COPY requirements-prod.txt .
RUN pip install --default-timeout=1000 --no-cache-dir -r requirements-prod.txt

# Copy the application code
COPY . .

# Ensure data directory exists for runtime SQLite predictions database
# Set ownership so appuser can write to /app/data and read /app/models
RUN mkdir -p /app/data /app/models \
    && chown -R appuser:appuser /app \
    && chmod -R 755 /app \
    && chmod -R 775 /app/data

# Switch to non-root user
USER appuser

# Expose port 8000 (Render sets PORT dynamically at runtime)
EXPOSE 8000

# Health check using standard library urllib (no curl needed in slim image)
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.getenv(\"PORT\", \"8000\")}/health')"

# Run FastAPI via uvicorn bound to 0.0.0.0:${PORT:-8000}.
# If FORWARDED_ALLOW_IPS is set, enable --proxy-headers and pass --forwarded-allow-ips; otherwise default to not trusting forwarded headers (--no-proxy-headers).
CMD ["sh", "-c", "PORT_VAL=${PORT:-8000}; if [ -n \"$FORWARDED_ALLOW_IPS\" ]; then exec uvicorn main:app --host 0.0.0.0 --port \"$PORT_VAL\" --proxy-headers --forwarded-allow-ips \"$FORWARDED_ALLOW_IPS\"; else exec uvicorn main:app --host 0.0.0.0 --port \"$PORT_VAL\" --no-proxy-headers; fi"]

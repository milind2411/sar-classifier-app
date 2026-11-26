FROM python:3.11.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    HOME=/home/user \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ORT_INTRA_OP_THREADS=2 \
    MAX_CONCURRENT_INFERENCE=2 \
    V3_PARALLEL_EXEC=1 \
    V3_PARALLEL_WORKERS=4

WORKDIR /app

# Install libgomp1 for OpenMP support (used by XGBoost and ONNX Runtime)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces strictly requires a non-root user with UID 1000
RUN useradd -m -u 1000 user

# Copy locked dependencies and install
COPY requirements.lock .
RUN pip install --default-timeout=1000 --no-cache-dir -r requirements.lock

# Copy application source code
COPY . .

# Ensure data and models directories exist and are owned by user 1000
# /app/data must be writable by UID 1000 for SQLite prediction persistence
RUN mkdir -p /app/data /app/models \
    && chown -R user:user /app \
    && chmod -R 755 /app \
    && chmod -R 775 /app/data

# Switch to non-root user (UID 1000)
USER user

# Hugging Face Space default container port (must match app_port in README.md front matter)
EXPOSE 7860

# Health check using Python standard library urllib on port 7860
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"

# Run FastAPI via uvicorn on port 7860 with proxy headers enabled for reverse proxy support
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port 7860 --proxy-headers --forwarded-allow-ips \"${FORWARDED_ALLOW_IPS:-*}\""]

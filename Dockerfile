# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Healthcare RAG Assistant
# ─────────────────────────────────────────────────────────────────────────────
#
# Design decisions:
#
# 1. Multi-stage build
#    Stage 1 (builder): installs dependencies with pip into a local wheel cache.
#    Stage 2 (runtime): copies only the installed packages — no build tools,
#    no cache files.  Result: ~200 MB smaller final image.
#
# 2. python:3.11-slim base
#    Slim image omits docs, test files, and most apt packages, shaving ~150 MB
#    vs the full image.  3.11 is the minimum version for the `X | Y` union type
#    syntax used in this codebase.
#
# 3. Non-root user
#    Running as a dedicated non-root user (appuser) limits the blast radius of
#    any container escape vulnerability — a critical baseline for healthcare data.
#
# 4. Model cache inside the image
#    The sentence-transformer model is downloaded at build time so the container
#    starts cold without needing internet access.  This also makes the image
#    self-contained for air-gapped deployments.
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: dependency builder ───────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install system build dependencies needed for faiss-cpu and numpy.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install into a local directory so we can copy just the packages to the
# runtime stage without dragging along pip's download cache.
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: runtime image ────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Create a non-root user.
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# Copy installed Python packages from the builder stage.
COPY --from=builder /install /usr/local

# Copy application source code.
COPY app/ ./app/

# Pre-download the embedding model at build time so the container is
# self-contained and cold starts are fast.
# The model is saved to HuggingFace's default cache: ~/.cache/huggingface/
RUN python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')" \
    && chown -R appuser:appuser /root

# Create the data directory for FAISS index persistence and set ownership.
RUN mkdir -p /app/data && chown -R appuser:appuser /app

USER appuser

# Expose the Uvicorn default port.
EXPOSE 8000

# Health check — Docker will mark the container unhealthy if /health returns
# non-2xx for 3 consecutive checks.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Start Uvicorn.  Use --workers 1 in this config; scale horizontally via
# container replicas rather than internal threading to avoid FAISS write races.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

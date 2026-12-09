# syntax=docker/dockerfile:1

# ==============================================================================
# Stage 1: Build React + Vite + TypeScript frontend
# ==============================================================================
FROM node:22-slim AS frontend-builder

WORKDIR /build/app/frontend

COPY app/frontend/package.json app/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund && npm cache clean --force

COPY app/frontend/ ./
RUN npm run build

# ==============================================================================
# Stage 2: Build Python virtualenv (PyTorch + jpegio + ML deps) & upstream clone
# ==============================================================================
FROM python:3.13-slim AS python-builder

ARG UPSTREAM_REPO_URL="https://github.com/qcf-568/DocTamper.git"
ARG UPSTREAM_COMMIT="2d53389932f72941575adbb595377955d366881c"
ARG CATNET_REPO_URL="https://github.com/mjkwon2021/CAT-Net.git"
ARG CATNET_COMMIT="5eb85900b0e72423c95a8d41bc835b86c8671f8a"
ARG PSCC_REPO_URL="https://github.com/proteus1991/PSCC-Net.git"
ARG PSCC_COMMIT="53e5ff77d8dc5feddda060cd085f9b765761f816"
# Override to https://download.pytorch.org/whl/cu126 (or cu128) for NVIDIA GPU builds.
ARG PYTORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"

ENV UV_COMPILE_BYTECODE=0 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=300 \
    UV_HTTP_RETRIES=5 \
    VIRTUAL_ENV=/opt/venv

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    libjpeg62-turbo-dev \
    && rm -rf /var/lib/apt/lists/*

# Clone pinned upstream model sources (DTD, CAT-Net, PSCC-Net) without .git history.
# (Swin-UPer and MVSS-Net are self-contained inside src/doctamper/models/.)
RUN git clone --filter=blob:none --no-checkout "${UPSTREAM_REPO_URL}" /opt/external/DocTamper \
    && git -C /opt/external/DocTamper checkout "${UPSTREAM_COMMIT}" \
    && rm -rf /opt/external/DocTamper/.git \
    && git clone --filter=blob:none --no-checkout "${CATNET_REPO_URL}" /opt/external/CAT-Net \
    && git -C /opt/external/CAT-Net checkout "${CATNET_COMMIT}" \
    && rm -rf /opt/external/CAT-Net/.git \
    && git clone --filter=blob:none --no-checkout "${PSCC_REPO_URL}" /opt/external/PSCC-Net \
    && git -C /opt/external/PSCC-Net checkout "${PSCC_COMMIT}" \
    && rm -rf /opt/external/PSCC-Net/.git /opt/external/PSCC-Net/checkpoint /opt/external/PSCC-Net/models/hrnet_w18_small_v2.pth

COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /usr/local/bin/uv

COPY app/backend/requirements.txt app/backend/requirements-ml.txt ./app/backend/
RUN uv venv "${VIRTUAL_ENV}" \
    && uv pip install --no-cache --python "${VIRTUAL_ENV}/bin/python" --index-url "${PYTORCH_INDEX_URL}" torch torchvision \
    && uv pip install --no-cache --python "${VIRTUAL_ENV}/bin/python" -r app/backend/requirements.txt -r app/backend/requirements-ml.txt \
    && find "${VIRTUAL_ENV}" -type d -name "__pycache__" -prune -exec rm -rf {} + \
    && find "${VIRTUAL_ENV}" -type f -name "*.pyc" -delete

# ==============================================================================
# Stage 3: Minimal production runtime (no build-essential, git, curl, or uv)
# ==============================================================================
FROM python:3.13-slim AS runtime

ARG CHECKPOINTS_GDRIVE_FOLDER_URL="https://drive.google.com/drive/folders/1W7VlK9L3gSCdBUc6j-KPJPDrw5293ahe?usp=drive_link"
ARG DOWNLOAD_DTD_CHECKPOINTS="true"
ARG DOWNLOAD_INCLUDE_LAST="false"
# Set --build-arg PREFETCH_CHECKPOINTS=true to bake checkpoints directly into the image.
ARG PREFETCH_CHECKPOINTS="false"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    DOCTAMPER_CHECKPOINTS_DIR=/app/checkpoints \
    DOCTAMPER_UPSTREAM_DIR=/app/external/DocTamper \
    CATNET_UPSTREAM=/app/external/CAT-Net \
    PSCC_NET_DIR=/app/external/PSCC-Net \
    DOCTAMPER_RESULTS_DIR=/app/results \
    AUTO_DOWNLOAD_CHECKPOINTS=true \
    CHECKPOINTS_GDRIVE_FOLDER_URL="${CHECKPOINTS_GDRIVE_FOLDER_URL}" \
    DOWNLOAD_DTD_CHECKPOINTS="${DOWNLOAD_DTD_CHECKPOINTS}" \
    DOWNLOAD_INCLUDE_LAST="${DOWNLOAD_INCLUDE_LAST}"

WORKDIR /app

# Runtime-only shared libraries for OpenCV, jpegio, PyTorch OpenMP, and TLS certificates
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libglib2.0-0 \
    libgomp1 \
    libjpeg62-turbo \
    && rm -rf /var/lib/apt/lists/*

# Copy prebuilt virtualenv and pinned upstream model sources from builder stage
COPY --from=python-builder /opt/venv /opt/venv
COPY --from=python-builder /opt/external /app/external

# Copy checkpoint downloader & entrypoint before app code so code edits never invalidate prefetch cache
COPY scripts/download_checkpoints.py ./scripts/download_checkpoints.py
COPY docker-entrypoint.sh ./docker-entrypoint.sh
RUN chmod +x /app/docker-entrypoint.sh /app/scripts/download_checkpoints.py \
    && mkdir -p "${DOCTAMPER_CHECKPOINTS_DIR}"

# Optionally prefetch & verify weights at build time from Google Drive folder + DTD artifacts
RUN if [ "${PREFETCH_CHECKPOINTS}" = "true" ]; then \
        python /app/scripts/download_checkpoints.py \
            --checkpoints-dir "${DOCTAMPER_CHECKPOINTS_DIR}" \
            --gdrive-folder-url "${CHECKPOINTS_GDRIVE_FOLDER_URL}"; \
    fi

# Copy application source, verified experiment artifacts, and compiled frontend last for fast rebuilds
COPY pyproject.toml ./
COPY src/ ./src/
COPY app/backend/ ./app/backend/
COPY results/ ./results/
COPY --from=frontend-builder /build/app/frontend/dist ./app/frontend/dist

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)" || exit 1

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]

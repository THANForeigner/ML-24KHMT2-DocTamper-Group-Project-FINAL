#!/usr/bin/env bash
set -euo pipefail

CHECKPOINTS_DIR="${DOCTAMPER_CHECKPOINTS_DIR:-/app/checkpoints}"
AUTO_DOWNLOAD="${AUTO_DOWNLOAD_CHECKPOINTS:-true}"
GDRIVE_FOLDER_URL="${CHECKPOINTS_GDRIVE_FOLDER_URL:-https://drive.google.com/drive/folders/1W7VlK9L3gSCdBUc6j-KPJPDrw5293ahe?usp=drive_link}"

if [[ "${AUTO_DOWNLOAD,,}" == "true" || "${AUTO_DOWNLOAD}" == "1" ]]; then
    echo "[entrypoint] Syncing & verifying checkpoints in ${CHECKPOINTS_DIR}..."
    python /app/scripts/download_checkpoints.py \
        --checkpoints-dir "${CHECKPOINTS_DIR}" \
        --gdrive-folder-url "${GDRIVE_FOLDER_URL}"
else
    echo "[entrypoint] AUTO_DOWNLOAD_CHECKPOINTS=${AUTO_DOWNLOAD}; skipping automatic checkpoint download."
fi

exec "$@"

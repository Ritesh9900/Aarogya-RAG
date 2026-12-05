#!/usr/bin/env bash
set -euo pipefail

echo "[rollback] Restoring previous stable frontend and backend images (Qdrant volume preserved)..."

if [[ -f deployment/.last_good_images ]]; then
  # shellcheck disable=SC1091
  source deployment/.last_good_images
  export BACKEND_IMAGE="${PREV_BACKEND:-aarogya-backend:latest}"
  export FRONTEND_IMAGE="${PREV_FRONTEND:-aarogya-frontend:latest}"
fi

docker compose -f docker-compose.yml up -d --no-build --wait
python3 deployment/smoke_test.py
echo "[rollback] Rollback completed successfully."

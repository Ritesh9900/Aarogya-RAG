#!/usr/bin/env bash
set -euo pipefail

echo "[rollback] Reverting to previous backend/frontend images..."
if docker image inspect aarogya-backend:previous >/dev/null 2>&1; then
  docker tag aarogya-backend:previous aarogya-backend:latest
fi
if docker image inspect aarogya-frontend:previous >/dev/null 2>&1; then
  docker tag aarogya-frontend:previous aarogya-frontend:latest
fi

docker compose up -d --no-build --wait
echo "[rollback] Rollback completed."

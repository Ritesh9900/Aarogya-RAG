#!/usr/bin/env bash
set -euo pipefail

COMPOSE_FILES="-f docker-compose.yml"
if [[ "${1:-}" == "--prod" ]]; then
  COMPOSE_FILES="-f docker-compose.yml -f docker-compose.prod.yml"
fi

echo "[deploy] Validating Compose configuration..."
docker compose $COMPOSE_FILES config --quiet

echo "[deploy] Tagging previous backend/frontend images for rollback if present..."
docker tag aarogya-backend:latest aarogya-backend:previous 2>/dev/null || true
docker tag aarogya-frontend:latest aarogya-frontend:previous 2>/dev/null || true

echo "[deploy] Building and starting services..."
if ! docker compose $COMPOSE_FILES up -d --build --wait; then
  echo "[deploy] Startup or healthcheck failed! Triggering rollback..."
  bash deployment/rollback.sh
  exit 1
fi

echo "[deploy] Running smoke verification..."
python3 deployment/smoke_test.py

echo "[deploy] Deployment succeeded."

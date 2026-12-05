#!/usr/bin/env bash
set -euo pipefail

COMPOSE_FILES="-f docker-compose.yml"
PULL_MODE=false

for arg in "$@"; do
  case "$arg" in
    --prod) COMPOSE_FILES="-f docker-compose.yml -f docker-compose.prod.yml" ;;
    --pull) PULL_MODE=true ;;
  esac
done

echo "[deploy] Validating Compose configuration..."
docker compose $COMPOSE_FILES config --quiet

# Record current running container images for rollback
PREV_BACKEND="$(docker inspect --format='{{.Config.Image}}' aarogya-backend 2>/dev/null || echo 'aarogya-backend:latest')"
PREV_FRONTEND="$(docker inspect --format='{{.Config.Image}}' aarogya-frontend 2>/dev/null || echo 'aarogya-frontend:latest')"
cat > deployment/.last_good_images <<EOF
PREV_BACKEND=${PREV_BACKEND}
PREV_FRONTEND=${PREV_FRONTEND}
EOF
echo "[deploy] Recorded rollback targets: backend=${PREV_BACKEND}, frontend=${PREV_FRONTEND}"

if [[ "$PULL_MODE" == "true" ]]; then
  echo "[deploy] Pulling validated GHCR images (Qdrant volume untouched)..."
  docker compose $COMPOSE_FILES pull backend frontend
  UP_ARGS="--no-build --wait"
else
  echo "[deploy] Building local images..."
  UP_ARGS="--build --wait"
fi

echo "[deploy] Starting services..."
if ! docker compose $COMPOSE_FILES up -d $UP_ARGS; then
  echo "[deploy] Startup or healthcheck failed! Triggering rollback..."
  bash deployment/rollback.sh
  exit 1
fi

echo "[deploy] Running post-deployment smoke tests..."
if ! python3 deployment/smoke_test.py; then
  echo "[deploy] Smoke test failed! Triggering rollback..."
  bash deployment/rollback.sh
  exit 1
fi

echo "[deploy] Deployment succeeded (${BACKEND_IMAGE:-local}, ${FRONTEND_IMAGE:-local})."

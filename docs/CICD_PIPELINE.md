# Aarogya-RAG End-to-End CI/CD & LLMOps Pipeline

## 1. Branching Strategy & Workflows
- **Feature-branch workflow:** Develop on `feature/*` or `fix/*` branches, open PRs into `main`.
- **Three GitHub Actions workflows (`.github/workflows/`):**
  1. **`ci.yml`** (PRs to `main`, pushes to `feature/**` / `fix/**`): Parallel `backend-ci` (Ruff lint + format, `pytest --cov=app`, Bandit SAST, `pip-audit`) and `frontend-ci` (`pytest frontend/tests`). **Zero OpenAI API calls.**
  2. **`release.yml`** (Pushes to `main` / manual dispatch):
     - `ci-gate` → `ai-regression` (`safety_evaluation` + optional `--smoke` RAGAS + `quality_gates`) → `build-scan-publish` (Docker Buildx, **Trivy** `CRITICAL,HIGH` scan, push to **GHCR** tagged with `${{ github.sha }}`) → `deploy-self-hosted` (`deployment/deploy.sh --prod --pull`).
  3. **`full_evaluation.yml`** (Manual `workflow_dispatch`): Complete golden dataset RAGAS evaluation (`--mode all`) + `quality_gates` + report artifacts.

## 2. GitHub Secrets & Variables
Configure under **Repository → Settings → Secrets and variables → Actions**:
- **Secrets:** `OPENAI_API_KEY` (dedicated CI key with spend limit), optional `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`.
- **Variables:** `ENABLE_CI_RAGAS=true` (enables live smoke RAGAS in `release.yml`), `ENABLE_SELF_HOSTED_DEPLOY=true` (enables CD job when runner is online).
- `GITHUB_TOKEN` uses least-privilege permissions (`contents: read`, `packages: write` in `release.yml`).

## 3. Self-Hosted Runner Setup & Security
- Register under **Repository → Settings → Actions → Runners → New self-hosted runner** (WSL2 Linux runner recommended for Bash scripts).
- **Security rules:** Keep repository private, restrict `deploy-self-hosted` to `main` (`environment: production`), never run untrusted PR code on self-hosted runners, and keep runtime `.env` secrets only on the host machine.

## 4. Rollback & Data Preservation
- `deployment/deploy.sh` records current `aarogya-backend` and `aarogya-frontend` image tags into `deployment/.last_good_images` before pulling new GHCR images.
- If container startup, `/health/ready`, or `deployment/smoke_test.py` fails, `deployment/rollback.sh` restores previous images automatically.
- **Qdrant persistence:** `./qdrant_data` is never deleted or re-indexed during application rollbacks. *(Note: schema or embedding-model changes require a separate data migration strategy.)*

## 5. Interview Questions
1. *How do you control OpenAI costs in CI/CD?* (Mock all OpenAI calls in `ci.yml` PRs, run deterministic `safety_evaluation` at zero cost, gate `--smoke` RAGAS to `main` merges, and reserve `--full` evaluation for manual dispatch.)
2. *Why tag GHCR images with `${{ github.sha }}` instead of `latest`?* (Commit SHA tags give immutable, traceable artifacts so the exact image scanned by Trivy is deployed and rolled back deterministically.)

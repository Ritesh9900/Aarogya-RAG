# Security Review & Posture — Aarogya-RAG

## 1. Implemented Security Controls
- **Secrets Management**: `.env` is gitignored and excluded via `.dockerignore`; Docker images contain zero API keys.
- **Container Hardening**: Backend and frontend Dockerfiles run as **non-root users**; FastAPI and Qdrant communicate over the internal Docker bridge network while only Chainlit (`8500`) is user-facing.
- **Input & Payload Guards**: `RequestContextMiddleware` caps payloads at `MAX_REQUEST_BYTES=16384` (HTTP `413`); `PromptSecurityGuard` blocks injection/jailbreak patterns; Presidio masks PII before OpenAI/Langfuse calls.
- **Automated Scanning**:
  - **Bandit SAST**: `uv run bandit -r app frontend -x frontend/.venv,.venv -ll` -> `0` medium/high issues (`3814` lines scanned).
  - **Ruff**: `0` lint/format errors across `88` files.
  - **Trivy**: Configured in `.github/workflows/release.yml` to scan built Docker images before GHCR push.

## 2. Unresolved Risks & Mitigations
| Risk | Current State | Mitigation / Next Step |
|---|---|---|
| **Transitive CVE (`diskcache 5.6.3`)** | `pip-audit` flags `PYSEC-2026-2447` (no fix version upstream) | Monitor upstream `diskcache` / `ragas` dependency updates; avoid untrusted pickle deserialization |
| **Regex-based prompt/emergency guards** | Deterministic rules can miss novel adversarial/emergency phrasing | Combine with strict grounding, `EvidenceValidator`, and clear non-triage disclaimer |
| **Self-hosted runner exposure** | `release.yml` deploys via self-hosted runner | Restrict `release.yml` to protected `main` branch only; never run untrusted fork PRs on self-hosted runners |

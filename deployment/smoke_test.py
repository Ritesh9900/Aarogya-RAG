"""Post-deployment smoke test verifying Qdrant, FastAPI, and Chainlit containers."""

from __future__ import annotations

import argparse
import sys

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Dockerized Aarogya-RAG services.")
    parser.add_argument("--backend-url", default="http://127.0.0.1:8000")
    parser.add_argument("--frontend-url", default="http://127.0.0.1:8500")
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--with-query", action="store_true", help="Run 1 synthetic query.")
    args = parser.parse_args()

    try:
        q_resp = httpx.get(f"{args.qdrant_url}/collections/aarogya_medical", timeout=10.0)
        q_resp.raise_for_status()
        points_count = q_resp.json()["result"]["points_count"]
        print(f"[OK] Qdrant collection 'aarogya_medical' points_count={points_count}")

        b_resp = httpx.get(f"{args.backend_url}/health/ready", timeout=10.0)
        b_resp.raise_for_status()
        print(f"[OK] Backend /health/ready -> {b_resp.json()}")

        f_resp = httpx.get(args.frontend_url, timeout=10.0)
        f_resp.raise_for_status()
        print(f"[OK] Frontend Chainlit UI -> HTTP {f_resp.status_code}")

        if args.with_query:
            q_out = httpx.post(
                f"{args.backend_url}/api/v1/query",
                json={"query": "Diabetes ke common symptoms kya hain?", "language": "hinglish"},
                timeout=60.0,
            )
            q_out.raise_for_status()
            data = q_out.json()
            print(
                f"[OK] Synthetic query -> verified={data['is_verified']} "
                f"citations={len(data['citations'])} language={data['language']}"
            )
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] Smoke test failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

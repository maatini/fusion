#!/usr/bin/env python3
"""Example client: talk to the Fusion LiteLLM proxy via a plain HTTP request.

Run the proxy first:
    devbox run litellm-proxy   # port 28183

Then from another shell:
    devbox run proxy-test

For Docker (port 4000):
    export FUSION_PROXY_URL=http://localhost:4000/v1
    uv run python examples/test_proxy.py
"""

from __future__ import annotations

import os
import sys

import httpx
from rich import print as rprint


def _proxy_get(path: str, api_key: str) -> dict:
    base_url = os.environ.get("FUSION_PROXY_URL", "http://localhost:28183/v1")
    url = f"{base_url.rstrip('/')}/{path.lstrip('/')}"
    headers = {"Authorization": f"Bearer {api_key}"}
    with httpx.Client(timeout=10) as client:
        resp = client.get(url, headers=headers)
        resp.raise_for_status()
        return resp.json()


def _proxy_chat(model: str, api_key: str) -> str:
    base_url = os.environ.get("FUSION_PROXY_URL", "http://localhost:28183/v1")
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the single word: PONG"}],
        "temperature": 0.2,
        "max_tokens": 10,
    }
    with httpx.Client(timeout=120) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


def main() -> int:
    api_key = os.environ.get("LITELLM_MASTER_KEY", "sk-fusion-local-master")
    model = os.environ.get("FUSION_PROXY_MODEL", "commandcode/deepseek/deepseek-v4-pro")
    base_url = os.environ.get("FUSION_PROXY_URL", "http://localhost:28183/v1")

    rprint(f"Proxy: {base_url}")
    rprint(f"Model: {model}")

    try:
        models = _proxy_get("models", api_key)
        model_ids = [m["id"] for m in models.get("data", [])]
        rprint(f"Available models ({len(model_ids)}): {model_ids}")
    except Exception as exc:
        rprint(f"ERROR: cannot list models: {exc}")
        return 1

    if model not in model_ids:
        rprint(f"WARNING: requested model {model} not in proxy model list")

    try:
        content = _proxy_chat(model, api_key)
        rprint(f"Response: {content}")
    except Exception as exc:
        rprint(f"ERROR: chat completion failed: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

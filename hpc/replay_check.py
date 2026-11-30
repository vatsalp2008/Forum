"""Determinism check at the start of every cluster job (ADR-005 E3).

Sends one fixed request to this job's Ollama server (fresh model load, fixed
seed and temperature) and compares the reply's sha256 with the reference for
this model and GPU type, recorded by the first job that ran there. A different
reply means the platform does not repeat rooms exactly: the job stops before
spending any room.

Usage: python hpc/replay_check.py <model tag> [--reference hpc/reference_hashes.json]
Needs FORUM_OLLAMA_URL; NO_PROXY must cover 127.0.0.1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forum.llm import (  # noqa: E402
    DEFAULT_OLLAMA_NUM_BATCH,
    DEFAULT_OLLAMA_NUM_CTX,
    OLLAMA_PINNED_SAMPLING,
    OLLAMA_PRESENCE_PENALTY,
    gpu_name,
)

SYSTEM = "You are a voter in a research simulation. Answer in your own words."
USER = ("A state is considering a policy that would raise the cap on its rainy-day fund. "
        "In about 120 words, say what you think of it and why.")


def reply(url: str, model: str) -> str:
    c = httpx.Client(timeout=900, trust_env=False)
    for m in c.get(f"{url}/api/ps").json().get("models", []):
        c.post(f"{url}/api/generate", json={"model": m["name"], "keep_alive": 0})
    deadline = time.monotonic() + 120
    while c.get(f"{url}/api/ps").json().get("models"):
        if time.monotonic() > deadline:
            raise SystemExit("models did not unload")
        time.sleep(0.5)
    caps = c.post(f"{url}/api/show", json={"model": model}).json().get("capabilities") or []
    body = {"model": model, "stream": False, "keep_alive": "5m",
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}],
            "options": {**OLLAMA_PINNED_SAMPLING.get(model, {}), "temperature": 0.6, "seed": 7,
                        "num_ctx": DEFAULT_OLLAMA_NUM_CTX, "num_batch": DEFAULT_OLLAMA_NUM_BATCH,
                        "presence_penalty": OLLAMA_PRESENCE_PENALTY, "num_predict": 300}}
    if "thinking" in caps:
        body["think"] = False
    return c.post(f"{url}/api/chat", json=body).json()["message"]["content"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--reference", default=str(Path(__file__).with_name("reference_hashes.json")))
    args = ap.parse_args()
    url = os.environ.get("FORUM_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    digest = hashlib.sha256(reply(url, args.model).encode()).hexdigest()
    key = f"{args.model} | {gpu_name()}"
    path = Path(args.reference)
    refs = json.loads(path.read_text()) if path.exists() else {}
    if key not in refs:
        refs[key] = digest
        path.write_text(json.dumps(refs, indent=2, sort_keys=True))
        print(f"replay check: recorded the reference for {key}: {digest[:16]}")
        return 0
    if refs[key] != digest:
        print(f"replay check FAILED for {key}: {digest[:16]} != reference {refs[key][:16]}")
        return 1
    print(f"replay check ok for {key}: {digest[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

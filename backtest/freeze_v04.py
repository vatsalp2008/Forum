"""ADR-005 E1 freeze manifest: sha256 of everything the v0.4 runs depend on.

Records, before any development or test result is recorded and before any v0.4
room runs:
- every git-tracked file (code, prompts, scripts, tests, docs, all 152 measure
  files, the persona manifest), by path and sha256;
- the latent-class model stored in the persona library (version and sha256 of
  its JSON);
- the platform: Ollama version, full model digests, pinned sampling, context and
  batch sizes, the GPU type and the replay reference hashes.

Run after staging the files to freeze (git add), then commit and tag:
  python -m backtest.freeze_v04 backtest/test_set/freeze_v04.json
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LIBRARY = REPO / "personas" / "data" / "persona_library.duckdb"

PLATFORM = {
    "ollama_version": "0.40.19",
    "model_digests": {
        "qwen3.6:35b-a3b-q4_K_M": "07d35212591fc27746f0a317c975a6d68754fb38e9053d82e25f06057af28522",
        "gemma4:26b-a4b-it-qat": "2dd70431afed94dd3688d790443768c1487ed086b57147ff083851116ae4c4e4",
    },
    "gpu": "NVIDIA H200",
    "num_ctx": 16384,
    "num_batch": 512,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tracked_files(exclude: set[str]) -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True)
    return sorted(p for p in out.stdout.splitlines() if p and p not in exclude)


def latent_model() -> dict:
    import duckdb
    con = duckdb.connect(str(LIBRARY), read_only=True)
    version, model_json = con.execute("select version, model_json from latent_model").fetchone()
    return {"version": version, "sha256": hashlib.sha256(model_json.encode()).hexdigest()}


def build(out_rel: str) -> dict:
    from forum.llm import OLLAMA_PINNED_SAMPLING
    files = {p: sha256_file(REPO / p) for p in tracked_files({out_rel})}
    platform = dict(PLATFORM, sampling=OLLAMA_PINNED_SAMPLING,
                    replay_reference=json.loads((REPO / "hpc" / "reference_hashes.json").read_text()))
    body = {"adr": "ADR-005 E1", "files": files, "latent_model": latent_model(), "platform": platform}
    lines = [f"{p}  {h}" for p, h in files.items()]
    lines += [json.dumps(body["latent_model"], sort_keys=True), json.dumps(platform, sort_keys=True)]
    body["combined_sha256"] = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    return body


def main(argv: list[str]) -> None:
    out = Path(argv[0])
    rel = str(out.resolve().relative_to(REPO))
    manifest = build(rel)
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    n_measures = sum(1 for p in manifest["files"] if p.startswith("backtest/measures/"))
    print(f"wrote {rel}: {len(manifest['files'])} files ({n_measures} measure files); "
          f"combined sha256 {manifest['combined_sha256']}")


if __name__ == "__main__":
    main(sys.argv[1:])

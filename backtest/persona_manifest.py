"""The persona manifest (ADR-005 E1): every (state, seed) room's personas,
sampled once from the persona library and frozen as one JSON file.

Workers on the cluster read personas from it and never open the duckdb library,
which allows a single read-write process (personas/db.py). The manifest is also
what the pre-registration freezes: its sha256 is stamped on every room.

Usage:
  python -m backtest.persona_manifest build <out.json> --split dev --split test [--n 12] [--seeds 1-10]
Set FORUM_PERSONA_MANIFEST=<out.json> for runs to read it.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from personas.schema import Persona

MANIFEST_ENV = "FORUM_PERSONA_MANIFEST"
MANIFEST_VERSION = 1


def _key(state: str, seed: int) -> str:
    return f"{state}|{seed}"


def build(states: list[str], seeds: list[int], n_personas: int, db_path: Path | None = None) -> dict:
    """Sample every (state, seed) room's likely voters from the library."""
    from personas.db import connect, get_source_versions
    from personas.items import ATTITUDE_ITEMS_VERSION
    from personas.latent import LATENT_VERSION
    from personas.sample import require_attitudes, sample_personas
    from personas.schema import PopulationSpec

    con = connect(db_path)
    versions = get_source_versions(con)
    rooms = {}
    for state in sorted(set(states)):
        for seed in seeds:
            spec = PopulationSpec(name=f"{state}-likely-voters", state=state, n=n_personas, seed=seed,
                                  source_versions=versions, likely_voters=True)
            personas = sample_personas(con, spec)
            require_attitudes(personas)
            rooms[_key(state, seed)] = [p.model_dump(mode="json") for p in personas]
    con.close()
    return {"version": MANIFEST_VERSION, "library": versions, "attitude_items": ATTITUDE_ITEMS_VERSION,
            "latent": LATENT_VERSION, "n_personas": n_personas, "rooms": rooms}


def write(manifest: dict, path: Path) -> str:
    """Write the manifest (gzipped if the name ends in .gz, with a fixed
    timestamp so the bytes repeat). The digest is of the uncompressed text."""
    text = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    if str(path).endswith(".gz"):
        with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            gz.write(text.encode())
    else:
        path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


@lru_cache(maxsize=4)
def _load(path: str) -> tuple[dict, str]:
    data = Path(path).read_bytes()
    text = (gzip.decompress(data) if path.endswith(".gz") else data).decode()
    return json.loads(text), hashlib.sha256(text.encode()).hexdigest()


def active() -> str | None:
    return os.environ.get(MANIFEST_ENV) or None


def personas_for(state: str, seed: int, n_personas: int) -> tuple[list[Persona], dict]:
    """The frozen personas of a room, and the stamp to record with it."""
    path = active()
    if path is None:
        raise RuntimeError(f"{MANIFEST_ENV} is not set")
    manifest, digest = _load(path)
    if manifest.get("n_personas") != n_personas:
        raise ValueError(f"the manifest has {manifest.get('n_personas')} personas per room, "
                         f"this run wants {n_personas}")
    rows = manifest["rooms"].get(_key(state, seed))
    if rows is None:
        raise KeyError(f"the persona manifest has no room for {state} seed {seed}")
    stamp = {"manifest_sha256": digest, "library": manifest["library"],
             "attitude_items": manifest["attitude_items"], "latent": manifest["latent"]}
    return [Persona.model_validate(r) for r in rows], stamp


def main(argv: list[str] | None = None) -> None:
    import argparse

    from backtest.split_v04 import SPLIT_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build"])
    ap.add_argument("out")
    ap.add_argument("--split", action="append", default=[], help="dev and/or test (2026 measures)")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seeds", default="1-10")
    args = ap.parse_args(argv)
    lo, _, hi = args.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    # States from the frozen split (ADR-005 A2), so the manifest doesn't wait for curation.
    wanted, section, states = set(args.split or ["dev", "test"]), None, set()
    for line in SPLIT_FILE.read_text().splitlines():
        if line.startswith("## "):
            section = "test" if line.startswith("## Test") else "dev"
        elif line.startswith("  ") and section in wanted:
            states.add(line.split("|")[0].strip())
    states = sorted(states)
    digest = write(build(states, seeds, args.n), Path(args.out))
    print(f"wrote {args.out}: {len(states)} states x {len(seeds)} seeds x {args.n} personas; sha256 {digest}")


if __name__ == "__main__":
    main()

"""The persona manifest (ADR-005 E1): rooms read frozen personas from it, never
the duckdb library, and stamp its hash so different manifests never mix."""

import json

import pytest

import backtest.persona_manifest as pm
import backtest.run as run_mod
from backtest.run import _stub_personas, run_one


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    rooms = {f"WA|{s}": [p.model_dump(mode="json") for p in _stub_personas(4, "WA", s)] for s in (1, 2)}
    path = tmp_path / "manifest.json"
    digest = pm.write({"version": 1, "library": {"acs": "test"}, "attitude_items": "x", "latent": "y",
                       "n_personas": 4, "rooms": rooms}, path)
    monkeypatch.setenv(pm.MANIFEST_ENV, str(path))
    pm._load.cache_clear()
    return path, digest, rooms


def test_a_room_reads_its_personas_from_the_manifest_and_never_the_library(manifest, monkeypatch, tmp_path):
    _path, digest, rooms = manifest
    monkeypatch.setattr(run_mod, "connect", lambda *a, **k: pytest.fail("the library was opened"))
    monkeypatch.setattr(run_mod, "RUNS_DIR", tmp_path / "runs")
    report = run_one("wa_i1631", n_personas=4, seed=2, stub=True, blind=True)
    room = json.loads((tmp_path / "runs").glob("*/wa_i1631-seed2.json").__next__().read_text())
    assert [p["persona_id"] for p in room["personas"]] == [p["persona_id"] for p in rooms["WA|2"]]
    assert report.setup["persona_source"]["manifest_sha256"] == digest


def test_a_wrong_room_size_or_a_missing_room_is_refused(manifest):
    with pytest.raises(ValueError, match="4 personas per room"):
        pm.personas_for("WA", 1, 12)
    with pytest.raises(KeyError, match="GA seed 1"):
        pm.personas_for("GA", 1, 4)

"""Shared test fixtures.

Every test runs from a fresh temporary working directory. FORUM resolves its
persona library (personas/data/persona_library.duckdb) and run artifacts
(backtest/runs/) relative to the working directory, so without this the suite
would silently read the developer's real persona library and litter
backtest/runs/ with stub reports. Tests that need a library build their own in
tmp_path.

Model and server overrides (FORUM_GEMINI_MODEL, FORUM_OLLAMA_*) are cleared
too, so a developer's settings (shell or .env, which forum.cli loads at import)
can't change which models or server the tests see.
"""

import pytest

_MODEL_OVERRIDES = ("FORUM_GEMINI_MODEL", "FORUM_OLLAMA_MODEL", "FORUM_OLLAMA_URL",
                    "FORUM_OLLAMA_NUM_CTX", "FORUM_OLLAMA_NUM_BATCH")


@pytest.fixture(autouse=True)
def _isolated_workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for var in _MODEL_OVERRIDES:
        monkeypatch.delenv(var, raising=False)

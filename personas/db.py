"""DuckDB connection and schema initialization for the persona library."""

from __future__ import annotations

from pathlib import Path

import duckdb

DB_PATH = Path("personas/data/persona_library.duckdb")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS acs_skeleton (
    state           VARCHAR NOT NULL,
    puma            VARCHAR NOT NULL,
    age_band        VARCHAR NOT NULL,
    sex             VARCHAR NOT NULL,
    race_eth        VARCHAR NOT NULL,
    education       VARCHAR NOT NULL,
    income_band     VARCHAR NOT NULL,
    person_weight   DOUBLE  NOT NULL,
    record_count    INTEGER NOT NULL, -- raw record count in this cell
    citizen         BOOLEAN           -- ACS CIT != 5. NULL only in libraries built
                                      -- before citizenship was recorded (rebuild them)
);

CREATE INDEX IF NOT EXISTS idx_acs_state ON acs_skeleton(state);

CREATE TABLE IF NOT EXISTS anes_priors (
    party_id        VARCHAR NOT NULL,
    education       VARCHAR NOT NULL,
    age_band        VARCHAR NOT NULL,
    p_climate_action_support  DOUBLE NOT NULL,
    p_gun_restriction_support DOUBLE NOT NULL,
    p_tax_on_rich_support     DOUBLE NOT NULL,
    ideology_score            DOUBLE NOT NULL,
    cell_n                    INTEGER NOT NULL,
    PRIMARY KEY (party_id, education, age_band)
);

CREATE TABLE IF NOT EXISTS cces_priors (
    -- Same schema/keys as anes_priors; a second issue-prior source (CES/CCES)
    -- that is blended with anes_priors at sample time (cell-N weighted).
    party_id        VARCHAR NOT NULL,
    education       VARCHAR NOT NULL,
    age_band        VARCHAR NOT NULL,
    p_climate_action_support  DOUBLE NOT NULL,
    p_gun_restriction_support DOUBLE NOT NULL,
    p_tax_on_rich_support     DOUBLE NOT NULL,
    ideology_score            DOUBLE NOT NULL,
    cell_n                    INTEGER NOT NULL,
    PRIMARY KEY (party_id, education, age_band)
);

CREATE TABLE IF NOT EXISTS party_id_distribution (
    -- conditional distribution P(party_id | demographic skeleton)
    age_band        VARCHAR NOT NULL,
    education       VARCHAR NOT NULL,
    race_eth        VARCHAR NOT NULL,
    p_dem           DOUBLE NOT NULL,
    p_ind           DOUBLE NOT NULL,
    p_rep           DOUBLE NOT NULL,
    cell_n          INTEGER NOT NULL,
    PRIMARY KEY (age_band, education, race_eth)
);

CREATE TABLE IF NOT EXISTS turnout_propensity (
    -- P(voted | age_band x education x race_eth) among adult citizens, from the
    -- CCES 2018 validated vote (voter-file match, not self-report). Used to
    -- weight the sampling pool toward the electorate (likely voters). Thin
    -- race cells back off to the (age x education) marginal; cell_n records
    -- the true race-cell count.
    age_band        VARCHAR NOT NULL,
    education       VARCHAR NOT NULL,
    race_eth        VARCHAR NOT NULL,
    p_vote          DOUBLE  NOT NULL,
    cell_n          INTEGER NOT NULL,
    PRIMARY KEY (age_band, education, race_eth)
);

CREATE TABLE IF NOT EXISTS party_state_targets (
    -- Party-ID shares among a state's adult citizens (CCES 2018, survey-
    -- weighted). The sampler rakes the national P(party | demographics) so
    -- each state's persona pool matches its own partisan balance.
    state           VARCHAR PRIMARY KEY,
    p_dem           DOUBLE  NOT NULL,
    p_ind           DOUBLE  NOT NULL,
    p_rep           DOUBLE  NOT NULL,
    n_respondents   INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS latent_model (
    -- ADR-005 B2: the frozen latent-class persona model (personas/latent.py):
    -- classes, item probabilities and P(class | party, age, education, race),
    -- as one JSON document per version.
    version     VARCHAR PRIMARY KEY,
    model_json  VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS party_voter_targets (
    -- ADR-005 B1 (revised, deviation log). Party-ID shares of a state's likely
    -- electorate: independents from CES 2024 validated voters (shrunk toward
    -- the national share), Democrats and Republicans split so the implied 2024
    -- presidential vote equals the state's real result. Likely-voter samples
    -- are raked to these after turnout weighting.
    state           VARCHAR PRIMARY KEY,
    p_dem           DOUBLE  NOT NULL,
    p_ind           DOUBLE  NOT NULL,
    p_rep           DOUBLE  NOT NULL,
    n_respondents   INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS item_priors (
    -- Answer shares of the ADR-003 survey concepts (personas/items.py), weighted
    -- and citizens-only, per (party x education x age band) cell. Rows with
    -- education = age_band = '*' are party-level, the fallback for thin cells.
    -- Cells with fewer than MIN_CELL_RESPONDENTS respondents are not stored.
    item        VARCHAR NOT NULL,   -- concept id, or 'ideology'
    source      VARCHAR NOT NULL,   -- e.g. 'cces:CC18_320a'
    party_id    VARCHAR NOT NULL,
    education   VARCHAR NOT NULL,
    age_band    VARCHAR NOT NULL,
    level       VARCHAR NOT NULL,
    share       DOUBLE  NOT NULL,
    n           INTEGER NOT NULL,   -- respondents with a valid answer in the cell
    PRIMARY KEY (item, source, party_id, education, age_band, level)
);

CREATE TABLE IF NOT EXISTS item_priors_meta (
    -- Which ATTITUDE_ITEMS_VERSION each survey's item rows were built with.
    -- Kept out of source_versions on purpose: persona ids hash those, and the
    -- v0.2 before/after comparison needs the same people as v0.1 (ADR-003).
    survey      VARCHAR PRIMARY KEY,
    version     VARCHAR NOT NULL,
    built_at    TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS source_versions (
    source_name   VARCHAR PRIMARY KEY,
    version       VARCHAR NOT NULL,
    loaded_at     TIMESTAMP NOT NULL
);
"""


def connect(db_path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Open (or create) the persona library database."""
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA_SQL)
    _migrate(con)
    return con


def _migrate(con: duckdb.DuckDBPyConnection) -> None:
    """Bring libraries built by older FORUM versions up to the current schema.

    New columns arrive as NULL; the sampler refuses NULL citizenship rather
    than guessing, so an old library must be rebuilt before sampling.
    """
    cols = {
        r[0] for r in con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'acs_skeleton'"
        ).fetchall()
    }
    if "citizen" not in cols:
        con.execute("ALTER TABLE acs_skeleton ADD COLUMN citizen BOOLEAN")


def record_source_version(
    con: duckdb.DuckDBPyConnection, source_name: str, version: str
) -> None:
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    con.execute(
        """
        INSERT INTO source_versions(source_name, version, loaded_at)
        VALUES (?, ?, ?)
        ON CONFLICT (source_name) DO UPDATE
            SET version = excluded.version, loaded_at = excluded.loaded_at
        """,
        [source_name, version, now],
    )


def write_item_priors(con: duckdb.DuckDBPyConnection, survey: str, rows: list[dict]) -> int:
    """Replace one survey's item_priors rows and record the items version."""
    from datetime import UTC, datetime

    import pandas as pd

    from personas.items import ATTITUDE_ITEMS_VERSION

    con.execute("DELETE FROM item_priors WHERE source LIKE ?", [f"{survey}:%"])
    if rows:
        frame = pd.DataFrame(rows)
        con.register("item_rows", frame)
        cols = ", ".join(frame.columns)
        con.execute(f"INSERT INTO item_priors ({cols}) SELECT {cols} FROM item_rows")
        con.unregister("item_rows")
    con.execute(
        """
        INSERT INTO item_priors_meta(survey, version, built_at) VALUES (?, ?, ?)
        ON CONFLICT (survey) DO UPDATE SET version = excluded.version, built_at = excluded.built_at
        """,
        [survey, ATTITUDE_ITEMS_VERSION, datetime.now(UTC)],
    )
    return len(rows)


def get_item_priors_versions(con: duckdb.DuckDBPyConnection) -> dict[str, str]:
    rows = con.execute("SELECT survey, version FROM item_priors_meta").fetchall()
    return {survey: version for survey, version in rows}


def get_source_versions(con: duckdb.DuckDBPyConnection) -> dict[str, str]:
    rows = con.execute("SELECT source_name, version FROM source_versions").fetchall()
    return {name: version for name, version in rows}

"""Cooperative Election Study (CES) 2022 and 2024, for v0.3 (docs/adr/0004).

The 2026 test measures are decided by 2026 midterm voters, so v0.3 replaces
three persona inputs that v0.2 took from CCES 2018:

- **State party targets: CES 2024**, adult citizens, `commonweight`. Party
  balance has moved since 2018.
- **Turnout propensity: CES 2022**, the most recent midterm with validated
  vote (`TS_g2022`, a TargetSmart match). A midterm electorate is older than a
  presidential one, so 2024 turnout would overweight young voters in a 2026
  midterm. Unmatched respondents count as non-voters, the first specification
  in the CES guide, as CCES 2018 was used.
- **Attitude items for the test measures' topics: CES 2024** (the "ces24"
  sources in personas/items.py), each with the weight of its survey wave.

Both files code answers as numbers, where the CCES 2018 file used text labels.
The codes below are from the CES 2024 questionnaire and guide, and match the
2022 guide: educ 1-6, race 1-8, hispanic and cit1 1 = yes, pid7 1-7 (8 = not
sure), TS_g 1-6 = voted, 7 = did not vote, missing = unmatched.

The CES Common Content is CC0 on the Harvard Dataverse:
- 2024: doi:10.7910/DVN/X11EP6, `CCES24_Common_OUTPUT_vv_topost_final.csv`
- 2022: doi:10.7910/DVN/PR4L8P, `CCES22_Common_OUTPUT_vv_topost.csv`
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from personas.cces_loader import WEIGHT_VAR, _party_targets, _replace_table, _turnout_table
from personas.db import record_source_version, write_item_priors
from personas.items import item_share_rows, sources_for

CES24_CSV = Path("personas/data/raw/ces2024/CCES24_Common_OUTPUT_vv_topost_final.csv")
CES22_CSV = Path("personas/data/raw/ces2022/CCES22_Common_OUTPUT_vv_topost.csv")
CES_VERSION = "2024_cc+2022_vv"
ITEM_SURVEY = "ces24"

_FIPS_TO_USPS = {
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC",
    12: "FL", 13: "GA", 15: "HI", 16: "ID", 17: "IL", 18: "IN", 19: "IA", 20: "KS",
    21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA", 26: "MI", 27: "MN", 28: "MS",
    29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY",
    37: "NC", 38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC",
    46: "SD", 47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV",
    55: "WI", 56: "WY",
}
# pid7: leaners count with their party, as in the CCES 2018 recode.
_PARTY = {1: "dem", 2: "dem", 3: "dem", 4: "ind", 5: "rep", 6: "rep", 7: "rep"}
_EDUCATION = {1: "lt_hs", 2: "hs", 3: "some_college", 4: "some_college", 5: "bachelors",
              6: "graduate"}
# Mirrors the ACS recode: any Hispanic origin -> hispanic; Middle Eastern ->
# white_nh (the Census classifies MENA respondents as White).
_RACE = {1: "white_nh", 2: "black_nh", 4: "asian_nh", 8: "white_nh", 5: "other_nh",
         6: "other_nh", 7: "other_nh"}
_CORE = ["birthyr", "educ", "race", "hispanic", "cit1", "inputstate", "pid7", WEIGHT_VAR]


def _age_band(age: float) -> str | None:
    if pd.isna(age) or age < 18:
        return None
    if age <= 29:
        return "18-29"
    if age <= 44:
        return "30-44"
    if age <= 64:
        return "45-64"
    return "65+"


def recode(df: pd.DataFrame, survey_year: int) -> pd.DataFrame:
    """Add the persona-cell columns (party_id, education, age_band, race_eth,
    citizen, state) to a CES frame, from its numeric codes."""
    num = {c: pd.to_numeric(df[c], errors="coerce") for c in _CORE}
    hispanic = (num["hispanic"] == 1) | (num["race"] == 3)
    return df.assign(
        party_id=num["pid7"].map(_PARTY),
        education=num["educ"].map(_EDUCATION),
        age_band=(survey_year - num["birthyr"]).map(_age_band),
        race_eth=num["race"].map(_RACE).where(~hispanic, "hispanic"),
        citizen=num["cit1"] == 1,
        state=num["inputstate"].map(_FIPS_TO_USPS),
        **{WEIGHT_VAR: num[WEIGHT_VAR].fillna(0.0)},
    )


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"CES file not found at {path}. Download it (CC0, no login) from the Harvard "
            f"Dataverse; see personas/ces_loader.py.")
    try:
        return pd.read_csv(path, usecols=columns, low_memory=False)
    except ValueError as e:      # a usecols entry is absent
        raise KeyError(f"CES columns not found in {path.name} ({e}). Verify the variable "
                       f"map in personas/ces_loader.py against the CES guide.") from e


def load_ces(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Replace the CCES 2018 party targets and turnout with CES 2024 and 2022,
    and load the CES 2024 attitude items. Run after load_cces."""
    item_sources = sources_for(ITEM_SURVEY)
    cols24 = list(_CORE)
    for _, src in item_sources:
        cols24 += [c for c in (src.var, src.weight_var) if c not in cols24]
    ces24 = recode(_read(CES24_CSV, cols24), survey_year=2024)
    targets = _party_targets(ces24)

    citizens = ces24[ces24["citizen"]]
    item_rows = [row for item, src in item_sources
                 for row in item_share_rows(citizens, item, src)]
    n_items = write_item_priors(con, ITEM_SURVEY, item_rows)

    ces22 = recode(_read(CES22_CSV, [*_CORE, "TS_g2022"]), survey_year=2022)
    validated = pd.to_numeric(ces22["TS_g2022"], errors="coerce")
    ces22 = ces22.assign(voted=validated.between(1, 6))   # 7 = no vote; missing = unmatched
    turnout = _turnout_table(ces22)

    _replace_table(con, "party_state_targets", targets)
    _replace_table(con, "turnout_propensity", turnout)
    record_source_version(con, "ces", CES_VERSION)
    return {"party_targets": len(targets), "turnout": len(turnout), "items": n_items}

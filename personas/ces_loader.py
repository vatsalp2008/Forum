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

from personas import latent
from personas.cces_loader import WEIGHT_VAR, _party_targets, _replace_table, _turnout_table
from personas.db import record_source_version, write_item_priors
from personas.items import item_share_rows, sources_for

CES24_CSV = Path("personas/data/raw/ces2024/CCES24_Common_OUTPUT_vv_topost_final.csv")
CES22_CSV = Path("personas/data/raw/ces2022/CCES22_Common_OUTPUT_vv_topost.csv")
# MIT Election Data and Science Lab, U.S. President 1976-2024 (CC0), md5 405af83db7625cb35d8c19a5ebe029ff.
PRES_CSV = Path("personas/data/raw/medsl/1976-2024-president.csv")
CES_VERSION = "2024_cc+2022_vv+2024_voters"
ITEM_SURVEY = "ces24"
# ADR-005 B1: a state's voter target counts as this many national pseudo-respondents.
VOTER_TARGET_SHRINK = 100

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


def pres_2024_dem_share(path: Path | None = None) -> dict[str, float]:
    """Each state's 2024 two-party Democratic share of the presidential vote
    (MIT Election Data and Science Lab, CC0, doi:10.7910/DVN/42MVDX)."""
    df = pd.read_csv(path or PRES_CSV)
    d = df[df["year"] == 2024]
    g = d.groupby(["state_po", "party_simplified"])["candidatevotes"].sum().unstack(fill_value=0)
    return {s: float(v) for s, v in (g["DEMOCRAT"] / (g["DEMOCRAT"] + g["REPUBLICAN"])).items()}


def voter_party_targets(df: pd.DataFrame, pres: dict[str, float],
                        shrink: float = VOTER_TARGET_SHRINK) -> pd.DataFrame:
    """Party-ID shares of each state's likely electorate (ADR-005 B1, as revised
    in its deviation log): the electorate votes as the state did in 2024.

    `df` is a recoded CES 2024 frame with `voted24`, `vvweight`, `vvweight_post`
    and `pres24` (CC24_410: 1 Harris, 2 Trump).
    - h_party: national share voting Harris among each party's validated
      two-party voters (vvweight_post).
    - independent share: the state's validated voters (vvweight), shrunk toward
      the national voter share with `shrink` pseudo-respondents.
    - the Democratic share solves dem*h_dem + ind*h_ind + rep*h_rep = the
      state's 2024 two-party Democratic share, so the persona electorate's
      implied 2024 vote matches the real one.
    """
    voters = df[df["voted24"] & df["citizen"]].dropna(subset=["party_id", "state"])
    two = voters[voters["pres24"].isin([1, 2])]
    h = {}
    for k in ("dem", "ind", "rep"):
        g = two[two["party_id"] == k]
        total = float(g["vvweight_post"].sum())
        h[k] = float((g["vvweight_post"] * (g["pres24"] == 1)).sum() / total) if total > 0 else 0.5
    w = voters["vvweight"]
    national_ind = float(w[voters["party_id"] == "ind"].sum() / w.sum())
    rows: list[dict] = []
    for state, dem2 in sorted(pres.items()):
        grp = voters[voters["state"] == state]
        n = len(grp)
        wg = grp["vvweight"]
        raw_ind = float(wg[grp["party_id"] == "ind"].sum() / wg.sum()) if wg.sum() > 0 else national_ind
        ind = (n * raw_ind + shrink * national_ind) / (n + shrink)
        dem = (dem2 - ind * h["ind"] - (1 - ind) * h["rep"]) / (h["dem"] - h["rep"])
        dem = min(max(dem, 0.02), 1 - ind - 0.02)
        rows.append({"state": state, "p_dem": dem, "p_ind": ind, "p_rep": 1 - ind - dem,
                     "n_respondents": int(n)})
    return pd.DataFrame(rows, columns=["state", "p_dem", "p_ind", "p_rep", "n_respondents"])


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

    voters24 = recode(_read(CES24_CSV, [*_CORE, "TS_g2024", "vvweight", "vvweight_post", "CC24_410"]),
                      survey_year=2024)
    voters24 = voters24.assign(
        voted24=pd.to_numeric(voters24["TS_g2024"], errors="coerce").between(1, 6),
        vvweight=pd.to_numeric(voters24["vvweight"], errors="coerce").fillna(0.0),
        vvweight_post=pd.to_numeric(voters24["vvweight_post"], errors="coerce").fillna(0.0),
        pres24=pd.to_numeric(voters24["CC24_410"], errors="coerce"))
    voter_targets = voter_party_targets(voters24, pres_2024_dem_share())

    _replace_table(con, "party_state_targets", targets)
    _replace_table(con, "party_voter_targets", voter_targets)
    _replace_table(con, "turnout_propensity", turnout)
    record_source_version(con, "ces", CES_VERSION)
    return {"party_targets": len(targets), "voter_targets": len(voter_targets),
            "turnout": len(turnout), "items": n_items}


def load_latent(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Fit the ADR-005 B2 latent-class model on CES 2024 validated voters and
    store it in the library. Takes several minutes (13 class counts x 3 starts)."""
    cols = list(dict.fromkeys([*_CORE, "TS_g2024", "vvweight", *(it.var for it in latent.ALL_ITEMS)]))
    df = recode(_read(CES24_CSV, cols), survey_year=2024)
    voted = pd.to_numeric(df["TS_g2024"], errors="coerce").between(1, 6)
    w = pd.to_numeric(df["vvweight"], errors="coerce").fillna(0.0)
    cell_cols = ["party_id", "age_band", "education", "race_eth"]
    keep = voted & df["citizen"] & (w > 0) & df[cell_cols].notna().all(axis=1)
    d, wv = df[keep].reset_index(drop=True), w[keep].to_numpy()
    x = latent.encode(d)
    model = latent.select_model(x, wv, [len(it.categories) for it in latent.ALL_ITEMS])
    cells = latent.class_given_cell(model, x, wv, d[cell_cols])
    by_party = latent.party_theta(model, x, wv, d["party_id"])
    con.execute("DELETE FROM latent_model WHERE version = ?", [latent.LATENT_VERSION])
    con.execute("INSERT INTO latent_model VALUES (?, ?)",
                [latent.LATENT_VERSION, latent.model_to_json(model, cells, by_party)])
    return {"latent_k": model.k, "latent_n": int(len(d))}

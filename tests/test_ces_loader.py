"""CES 2022/2024 numeric recodes and load (ADR-004), on small synthetic files."""

import pandas as pd
import pytest

import personas.ces_loader as ces
from personas.ces_loader import load_ces, recode
from personas.db import connect, get_source_versions


def _frame(n=0, **cols):
    base = dict(birthyr=1990, educ=5, race=1, hispanic=2, cit1=1, inputstate=53, pid7=1,
                commonweight=1.0, CC24_324a=1, TS_g2024=1, vvweight=1.0, vvweight_post=1.0,
                CC24_410=1)
    base.update(cols)
    return pd.DataFrame([base] * max(n, 1))


def test_numeric_codes_become_persona_cells():
    df = pd.DataFrame(dict(
        birthyr=[1990, 1950, 2010, 1980], educ=[1, 4, 6, 5], race=[1, 8, 2, 4],
        hispanic=[2, 2, 2, 1], cit1=[1, 1, 2, 1], inputstate=[53, 23, 6, 99],
        pid7=[3, 4, 7, 8], commonweight=[1.0, None, 1.0, 2.0]))
    out = recode(df, survey_year=2024)
    ages = list(out["age_band"])
    assert ages[:2] == ["30-44", "65+"] and pd.isna(ages[2]) and ages[3] == "30-44"  # a 14-year-old
    assert list(out["education"]) == ["lt_hs", "some_college", "graduate", "bachelors"]
    assert list(out["race_eth"]) == ["white_nh", "white_nh", "black_nh", "hispanic"]
    assert list(out["party_id"])[:3] == ["dem", "ind", "rep"] and pd.isna(out["party_id"][3])
    assert list(out["citizen"]) == [True, True, False, True]
    assert list(out["state"])[:3] == ["WA", "ME", "CA"] and pd.isna(out["state"][3])
    assert out["commonweight"][1] == 0.0                              # missing weight -> 0


def test_load_replaces_targets_and_turnout_and_counts_unmatched_as_non_voters(tmp_path, monkeypatch):
    # 2024: Washington adult citizens, 3 Democrats per Republican (2 party targets need 100+).
    rows24 = [_frame(pid7=1) for _ in range(90)] + [_frame(pid7=7, CC24_410=2) for _ in range(30)]
    rows24 += [_frame(pid7=7, cit1=2) for _ in range(50)]                 # non-citizens ignored
    rows24 += [_frame(pid7=7, CC24_410=2, TS_g2024=None) for _ in range(20)]   # no vote record
    rows24 += [_frame(pid7=7, CC24_410=2, inputstate=23) for _ in range(10)]   # Maine voters
    path24 = tmp_path / "ces24.csv"
    pd.concat(rows24).to_csv(path24, index=False)
    # 2022: one cell; 10 matched voters, 10 matched non-voters (7), 20 unmatched (missing).
    turnout = [1] * 10 + [7] * 10 + [None] * 20
    path22 = tmp_path / "ces22.csv"
    pd.concat([_frame(TS_g2022=t) for t in turnout]).to_csv(path22, index=False)
    monkeypatch.setattr(ces, "CES24_CSV", path24)
    monkeypatch.setattr(ces, "CES22_CSV", path22)
    pres = tmp_path / "pres.csv"
    pd.DataFrame([dict(year=2024, state_po=s, party_simplified=p, candidatevotes=v, totalvotes=1000)
                  for s, p, v in [("WA", "DEMOCRAT", 600), ("WA", "REPUBLICAN", 400),
                                  ("ME", "DEMOCRAT", 520), ("ME", "REPUBLICAN", 480)]]).to_csv(pres, index=False)
    monkeypatch.setattr(ces, "PRES_CSV", pres)

    con = connect(tmp_path / "lib.duckdb")
    counts = load_ces(con)
    assert counts["party_targets"] == 1
    # The ADR-004 abortion concept, citizens only: all 120 citizens answered 1 (support).
    share = con.execute("SELECT share FROM item_priors WHERE source = 'ces24:CC24_324a' AND "
                        "party_id = 'dem' AND education = '*' AND level = 'support'").fetchone()[0]
    assert share == pytest.approx(1.0) and counts["items"] > 0
    dem, ind, rep = con.execute(
        "SELECT p_dem, p_ind, p_rep FROM party_state_targets WHERE state = 'WA'").fetchone()
    assert (dem, ind, rep) == pytest.approx((90 / 140, 0.0, 50 / 140))  # adult citizens, voters or not
    # ADR-005 B1 (revised): every Democrat voted Harris and every Republican Trump, no
    # independents, so the electorate's party split equals each state's 2024 two-party vote.
    wa = con.execute("SELECT p_dem, p_ind, p_rep FROM party_voter_targets WHERE state = 'WA'").fetchone()
    assert wa == pytest.approx((0.60, 0.0, 0.40))
    me = con.execute("SELECT p_dem, p_ind, p_rep FROM party_voter_targets WHERE state = 'ME'").fetchone()
    assert me == pytest.approx((0.52, 0.0, 0.48))
    assert counts["voter_targets"] == 2
    p_vote = con.execute("SELECT p_vote FROM turnout_propensity WHERE age_band = '30-44' "
                         "AND education = 'bachelors' AND race_eth = 'white_nh'").fetchone()[0]
    assert p_vote == pytest.approx(10 / 40)
    assert get_source_versions(con)["ces"] == ces.CES_VERSION


def test_a_missing_file_says_where_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setattr(ces, "CES24_CSV", tmp_path / "absent.csv")
    with pytest.raises(FileNotFoundError, match="Dataverse"):
        load_ces(connect(tmp_path / "lib.duckdb"))

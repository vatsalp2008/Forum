"""v0.2 persona attitudes (ADR-003): individual, coherent, survey-faithful
views, shown in words with no number a model could copy."""

import re

import pandas as pd
import pytest

from backtest.run import _stub_personas
from forum.prompts import render_persona_backstory
from personas.items import (
    CONCEPTS,
    LEVELS,
    Source,
    choose_level,
    concepts_for,
    item_share_rows,
    support_score,
    unit_draw,
)
from personas.sample import draw_attitudes, item_distribution, stub_attitudes

FIREARMS = concepts_for("firearms")


def _table(shares_by_item: dict[str, dict[str, float]], party="rep", n=500):
    """An in-memory item table with one cell per (item, source)."""
    table = {}
    for c in CONCEPTS:
        for src in c.sources:
            dist = shares_by_item.get(c.id, {"support": 0.5, "oppose": 0.5})
            table[(c.id, src.tag, party, "hs", "45-64")] = (dist, n)
    return table


def test_draws_are_deterministic_per_persona():
    table = _table({})
    a = draw_attitudes(table, "abc123", "rep", "hs", "45-64")
    b = draw_attitudes(table, "abc123", "rep", "hs", "45-64")
    assert a == b
    assert unit_draw("abc123", "climate") == unit_draw("abc123", "climate")
    assert unit_draw("abc123", "climate") != unit_draw("abc123", "labor")


def test_views_on_one_topic_are_coherent():
    """One number per topic: whoever backs the less popular rifle ban also backs
    the more popular background checks."""
    table = _table({"background_checks": {"support": 0.8, "oppose": 0.2},
                    "assault_rifle_ban": {"support": 0.3, "oppose": 0.7}})
    for i in range(300):
        attitudes, _ = draw_attitudes(table, f"p{i}", "rep", "hs", "45-64")
        levels = {a.item: a.level for a in attitudes}
        if levels["assault_rifle_ban"] == "support":
            assert levels["background_checks"] == "support"


def test_draw_frequencies_match_the_cell_shares():
    table = _table({"assault_rifle_ban": {"support": 0.3, "neither": 0.1, "oppose": 0.6}})
    counts = dict.fromkeys(LEVELS, 0)
    n = 4000
    for i in range(n):
        attitudes, shares = draw_attitudes(table, f"persona-{i}", "rep", "hs", "45-64")
        counts[next(a.level for a in attitudes if a.item == "assault_rifle_ban")] += 1
    assert counts["support"] / n == pytest.approx(0.3, abs=0.025)
    assert counts["neither"] / n == pytest.approx(0.1, abs=0.02)
    assert counts["oppose"] / n == pytest.approx(0.6, abs=0.025)
    share = next(s for s in shares if s.item == "assault_rifle_ban")
    assert (share.support, share.neither, share.oppose) == pytest.approx((0.3, 0.1, 0.6))


def test_choose_level_reads_the_cumulative_order():
    dist = {"support": 0.2, "neither": 0.3, "oppose": 0.5}
    assert choose_level(0.1, dist, LEVELS) == "support"
    assert choose_level(0.4, dist, LEVELS) == "neither"
    assert choose_level(0.99, dist, LEVELS) == "oppose"
    with pytest.raises(ValueError):
        choose_level(0.5, {}, LEVELS)


def test_two_surveys_blend_by_respondent_count_and_thin_cells_fall_back():
    concept = next(c for c in CONCEPTS if c.id == "background_checks")
    cces, anes = concept.sources
    table = {
        ("background_checks", cces.tag, "dem", "hs", "18-29"): ({"support": 1.0, "oppose": 0.0}, 300),
        ("background_checks", anes.tag, "dem", "hs", "18-29"): ({"support": 0.4, "neither": 0.2,
                                                                 "oppose": 0.4}, 100),
    }
    dist = item_distribution(table, concept.id, concept.sources, "dem", "hs", "18-29")
    assert dist["support"] == pytest.approx(0.75 * 1.0 + 0.25 * 0.4)
    assert dist["neither"] == pytest.approx(0.25 * 0.2)
    thin = {("background_checks", cces.tag, "dem", "hs", "18-29"): ({"support": 1.0}, 3),
            ("background_checks", cces.tag, "dem", "*", "*"): ({"support": 0.6, "oppose": 0.4}, 900)}
    assert item_distribution(thin, concept.id, (cces,), "dem", "hs", "18-29") == {
        "support": 0.6, "oppose": 0.4}


def test_item_shares_are_weighted_and_drop_non_answers():
    src = Source("cces", "Q", {"support": ("For",), "oppose": ("Against",)}, "w")
    df = pd.DataFrame({
        "party_id": ["rep"] * 6, "education": ["hs"] * 6, "age_band": ["30-44"] * 6,
        "Q": ["For", "Against", "Against", "Against", "Against", "skipped"],
        "w": [4.0, 1.0, 1.0, 1.0, 1.0, 50.0],
    })
    rows = {(r["education"], r["level"]): r for r in item_share_rows(df, "q", src)}
    assert rows[("hs", "support")]["share"] == pytest.approx(0.5)     # 4 / (4 + 4)
    assert rows[("hs", "support")]["n"] == 5                          # "skipped" dropped
    assert rows[("*", "oppose")]["share"] == pytest.approx(0.5)       # party-level fallback row


def test_support_score_counts_neither_as_half():
    assert support_score({"support": 0.4, "neither": 0.2, "oppose": 0.4}) == pytest.approx(0.5)


def test_backstory_has_views_in_words_and_no_numbers_codes_years_or_survey_names():
    persona = _stub_personas(1, "WA", 7)[0]
    text = render_persona_backstory(persona, "firearms")
    assert "Your general views:" in text
    assert "These are your general views." in text
    assert not re.search(r"\d", text)                                   # nothing to copy
    for leak in ("white_nh", "_25k", "some_college", "PUMA", "ANES", "CCES", "prior",
                 "starting beliefs", "starting point"):
        assert leak not in text
    assert sum(1 for line in text.splitlines() if line.startswith("- You ")) >= 2


def test_backstory_shows_only_the_measures_topic():
    persona = _stub_personas(1, "WA", 7)[0]
    firearms = render_persona_backstory(persona, "firearms")
    labor = render_persona_backstory(persona, "labor")
    assert "rifles" in firearms and "rifles" not in labor
    assert "minimum wage" in labor
    no_items = render_persona_backstory(persona, "drug-policy")
    assert "Your general views:" not in no_items and "Politically, you describe yourself" in no_items


def test_stub_personas_carry_attitudes_and_item_shares():
    attitudes, shares = stub_attitudes("stub-1-0000", "dem")
    topics = {a.topic for a in attitudes}
    assert {"firearms", "climate", "labor", "ideology"} <= topics
    assert len(shares) == len(CONCEPTS)
    assert all(p.attitudes for p in _stub_personas(5, "WA", 1))

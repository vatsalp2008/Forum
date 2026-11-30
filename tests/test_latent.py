"""Latent-class profiles (ADR-005 B2): the fit recovers known structure, draws
follow their cell, a profile depends only on the persona id, and the text a
persona reads carries no number, year or survey name."""

import re

import numpy as np
import pandas as pd
import pytest

import personas.latent as lat


def _planted(n=6000, seed=0, missing=0.1):
    """Two classes (60/40) on six binary items with opposite leanings."""
    rng = np.random.default_rng(seed)
    z = rng.random(n) < 0.6
    p = np.where(z[:, None], [0.9, 0.85, 0.8, 0.2, 0.15, 0.1], [0.1, 0.2, 0.25, 0.85, 0.9, 0.8])
    x = (rng.random((n, 6)) > p).astype(np.int64)        # category 0 = "support" w.p. p
    x[rng.random((n, 6)) < missing] = -1
    return x, np.ones(n)


def test_em_recovers_planted_classes_despite_missing_answers():
    x, w = _planted()
    m = lat.fit_em(x, w, k=2, seed=1, n_cats=[2] * 6)
    big = int(np.argmax(m.pi))
    assert m.pi[big] == pytest.approx(0.6, abs=0.03)
    support_big = [t[big, 0] for t in m.theta]
    assert support_big == pytest.approx([0.9, 0.85, 0.8, 0.2, 0.15, 0.1], abs=0.04)


def test_bic_picks_the_planted_number_of_classes():
    x, w = _planted(n=4000)
    assert lat.select_model(x, w, [2] * 6, k_range=(1, 2, 3), seeds=(1, 2)).k == 2


def test_draws_in_a_cell_follow_that_cells_mixture():
    cell = ("dem", "30-44", "bachelors", "white_nh")
    cells = {cell: np.array([0.7, 0.3])}
    flat = {it.key: np.tile(np.full(len(it.categories), 1 / len(it.categories)), (2, 1))
            for it in lat.ALL_ITEMS}
    flat["assault_rifle_ban"] = np.array([[0.9, 0.1], [0.2, 0.8]])
    theta = {p: dict(flat) for p in lat.PARTIES}
    draws = [lat.draw_profile(f"p{i}", cell, cells, theta) for i in range(6000)]
    share = np.mean([d["assault_rifle_ban"] == "support" for d in draws])
    assert share == pytest.approx(0.7 * 0.9 + 0.3 * 0.2, abs=0.02)
    assert np.mean([d["class"] == "0" for d in draws]) == pytest.approx(0.7, abs=0.02)
    assert lat.draw_profile("p1", cell, cells, theta) == draws[1]          # the id alone decides


def test_codes_collapse_to_categories_and_unknown_codes_are_missing():
    df = pd.DataFrame({it.var: [1] for it in lat.ALL_ITEMS})
    df.loc[1] = 99
    x = lat.encode(df)
    assert (x[0] >= 0).all() and (x[1] == -1).all()
    spend = lat.BY_KEY["spend_welfare"]
    assert spend.categories == ("more", "same", "less")


def test_class_probabilities_cover_every_cell_and_sum_to_one():
    x, w = _planted(n=2000)
    items = lat.ALL_ITEMS[:6]
    m = lat.fit_em(x, w, k=2, seed=1, n_cats=[2] * 6)
    rng = np.random.default_rng(3)
    cells = pd.DataFrame({"party_id": rng.choice(lat.PARTIES, 2000), "age_band": rng.choice(lat.AGES, 2000),
                          "education": rng.choice(lat.EDUCATIONS, 2000), "race_eth": "white_nh"})
    probs = lat.class_given_cell(m, x, w, cells)
    assert len(probs) == 3 * 4 * 5 * 5 and len(items) == 6
    assert all(abs(p.sum() - 1) < 1e-9 for p in probs.values())


def test_persona_text_has_no_number_year_or_survey_name():
    for it in lat.ALL_ITEMS:
        for text in it.phrases.values():
            assert not re.search(r"\d", text), text
            assert "CES" not in text and "survey" not in text.lower()
    assert set(lat.TOPIC_ITEMS) >= {"abortion", "taxes", "elections-voting", "LGBT", "other"}
    assert all(k in lat.BY_KEY for keys in lat.TOPIC_ITEMS.values() for k in keys)


def test_party_specific_answers_reproduce_each_partys_mix():
    """One class mixing parties: class-level answers blur them, the per-party
    answers keep each party's own observed share (ADR-005 B2)."""
    rng = np.random.default_rng(5)
    n = 4000
    party = pd.Series(rng.choice(["dem", "rep"], n))
    vote = np.where(party == "dem", rng.random(n) > 0.96, rng.random(n) > 0.04).astype(np.int64)
    x = np.column_stack([vote, rng.integers(0, 2, n)])
    m = lat.fit_em(x, np.ones(n), k=1, seed=1, n_cats=[2, 2])
    by = lat.party_theta(m, x, np.ones(n), party)
    assert by["dem"][0][0, 0] == pytest.approx(0.96, abs=0.02)
    assert by["rep"][0][0, 0] == pytest.approx(0.04, abs=0.02)
    assert m.theta[0][0, 0] == pytest.approx(0.5, abs=0.05)       # the class alone blurs them

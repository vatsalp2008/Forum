"""Latent-class persona profiles (ADR-005 B2).

A weighted latent-class model is fit to CES 2024 respondents validated as 2024
general-election voters (`TS_g2024` 1-6, `vvweight`). It covers about thirty issue
items plus profile items: 2024 presidential vote, ideology, importance of
religion, place, children, family income, union membership and home ownership.

A persona draws a class from P(class | party, age band, education, race), then
each item from its class. Its views are coherent across topics, and people in
one party disagree as real voters do: the persona text no longer leaves the
model to fill in a party stereotype. The model is class-level, so no persona
copies a respondent (the README principle and k-anonymity hold).

Every draw is seeded by `stable_hash`, never by the sampler's generator, so a
persona's profile depends only on its id and the frozen model.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from forum.determinism import stable_hash

LATENT_VERSION = "v0.4-2026-11-30"
K_RANGE = range(4, 17)        # ADR-005 B2: classes chosen by BIC in 4..16
SEEDS = (11, 12, 13)          # EM restarts per K; the best log-likelihood is kept
CELL_SHRINK = 30.0            # pseudo-respondents pulling a cell toward its broader group
PARTIES = ("dem", "ind", "rep")
AGES = ("18-29", "30-44", "45-64", "65+")
EDUCATIONS = ("lt_hs", "hs", "some_college", "bachelors", "graduate")
RACES = ("white_nh", "black_nh", "hispanic", "asian_nh", "other_nh")


@dataclass(frozen=True)
class ProfileItem:
    """One survey item: how its codes collapse to categories, and how a
    category reads in a persona's backstory (second person, plain words)."""

    key: str
    var: str
    codes: dict[int, str]                 # survey code -> category (others are missing)
    phrases: dict[str, str]               # category -> sentence ("" = say nothing)
    topics: tuple[str, ...] = ()          # eligible-list topics this view describes

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.codes.values()))


def _policy(key: str, var: str, obj: str, *topics: str) -> ProfileItem:
    return ProfileItem(key, var, {1: "support", 2: "oppose"},
                       {"support": f"You support {obj}.", "oppose": f"You oppose {obj}."}, topics)


def _spending(key: str, var: str, area: str, *topics: str) -> ProfileItem:
    return ProfileItem(key, var, {1: "more", 2: "more", 3: "same", 4: "less", 5: "less"},
                       {"more": f"You want your state to spend more on {area}.",
                        "same": f"You would keep your state's spending on {area} about the same.",
                        "less": f"You want your state to spend less on {area}."}, topics)


ITEMS: tuple[ProfileItem, ...] = (
    # Firearms and policing (CC24_321).
    _policy("assault_rifle_ban", "CC24_321a", "banning assault rifles", "firearms"),
    _policy("concealed_carry_easier", "CC24_321b", "making it easier to get a concealed-carry permit",
            "firearms"),
    _policy("background_checks", "CC24_321c", "criminal background checks on all gun sales", "firearms"),
    _policy("more_police", "CC24_321d", "putting more police on the street, even if it means less "
            "money for other public services", "criminal-justice"),
    _policy("fewer_police", "CC24_321e", "putting fewer police on the street and spending more on "
            "other public services", "criminal-justice"),
    # Immigration (CC24_323, CC24_340f).
    _policy("legal_status", "CC24_323a", "legal status for undocumented immigrants who have worked and "
            "paid taxes for several years and have no felony convictions", "immigration"),
    _policy("border_patrols", "CC24_323b", "more border patrols on the border with Mexico", "immigration"),
    _policy("border_wall", "CC24_323c", "building a wall on the border with Mexico", "immigration"),
    _policy("dreamers", "CC24_323d", "a path to citizenship for immigrants brought to the country "
            "as children", "immigration"),
    _policy("deny_asylum", "CC24_340f", "denying asylum to immigrants who cross the border illegally",
            "immigration"),
    # Abortion (CC24_324, CC24_444c).
    _policy("abortion_choice", "CC24_324a", "always allowing a woman to get an abortion as a matter of "
            "choice", "abortion"),
    _policy("abortion_limited", "CC24_324b", "allowing abortion only in cases of rape, incest or danger "
            "to the woman's life", "abortion"),
    _policy("abortion_ban", "CC24_324c", "making abortion illegal in all circumstances", "abortion"),
    _policy("abortion_access", "CC24_324d", "expanding access to abortion, including making it more "
            "affordable", "abortion"),
    _policy("abortion_pills_mail", "CC24_444c", "banning abortion pills sent by mail", "abortion"),
    # Environment and energy (CC24_326).
    _policy("epa_co2", "CC24_326a", "letting the Environmental Protection Agency regulate carbon dioxide "
            "emissions", "climate-energy"),
    _policy("renewables_share", "CC24_326b", "requiring that a set share of electricity come from "
            "renewable sources such as wind and solar", "climate-energy"),
    _policy("epa_enforcement", "CC24_326c", "stronger enforcement of clean air and water laws, even if "
            "it costs jobs", "climate-energy"),
    _policy("more_fossil", "CC24_326d", "increasing fossil fuel production in the United States",
            "climate-energy"),
    _policy("halt_leases", "CC24_326e", "halting new oil and gas leases on federal lands", "climate-energy"),
    # Housing, health care, student loans (CC24_328, CC24_323f).
    _policy("relax_zoning", "CC24_328a", "relaxing local zoning laws to allow more apartments and condos",
            "housing"),
    _policy("housing_incentives", "CC24_328b", "tax incentives for developers to build homes for "
            "low-income families", "housing"),
    _policy("medicaid_work", "CC24_328c", "requiring able-bodied adults without dependents to work in "
            "order to get Medicaid", "healthcare"),
    _policy("repeal_aca", "CC24_328d", "repealing the Affordable Care Act", "healthcare"),
    _policy("expand_medicaid", "CC24_328e", "expanding Medicaid to cover more low-income people",
            "healthcare"),
    _policy("student_loans", "CC24_323f", "forgiving part of each person's student loan debt"),
    # Marriage and trans-related state policy (CC24_340c, CC24_444a-b), vouchers (CC24_444f).
    _policy("same_sex_marriage", "CC24_340c", "requiring federal agencies to recognize same-sex and "
            "interracial marriages", "LGBT"),
    _policy("trans_surgery_minors", "CC24_444a", "preventing gender transition surgery for minors",
            "LGBT"),
    _policy("pronoun_consent", "CC24_444b", "requiring parental consent before teachers call a student "
            "by a different name or pronoun", "LGBT", "education"),
    _policy("school_vouchers", "CC24_444f", "vouchers that help families pay for private or charter "
            "schools", "education"),
    # Federal taxes (CC24_341a-c).
    _policy("extend_tax_cuts", "CC24_341a", "extending the federal income tax cuts from Donald Trump's "
            "first term", "taxes"),
    _policy("corporate_tax", "CC24_341b", "raising the corporate income tax", "taxes"),
    _policy("tax_high_earners", "CC24_341c", "raising income taxes on people with very high incomes",
            "taxes"),
    # State spending priorities (CC24_443).
    _spending("spend_welfare", "CC24_443_1", "welfare", "taxes", "labor-wages", "economy"),
    _spending("spend_health", "CC24_443_2", "health care", "healthcare"),
    _spending("spend_education", "CC24_443_3", "education", "education", "taxes"),
    _spending("spend_police", "CC24_443_4", "law enforcement", "criminal-justice"),
    _spending("spend_infrastructure", "CC24_443_5", "roads and other infrastructure", "economy",
              "government-admin", "other"),
    # Elections and trust (CC24_421, CC24_423-424).
    ProfileItem("elections_fair", "CC24_421_1",
                {1: "agree", 2: "agree", 3: "unsure", 4: "disagree", 5: "disagree"},
                {"agree": "You believe elections in the United States are fair.",
                 "unsure": "You are unsure whether elections in the United States are fair.",
                 "disagree": "You doubt that elections in the United States are fair."},
                ("elections-voting",)),
    ProfileItem("state_elections_fair", "CC24_421_2",
                {1: "agree", 2: "agree", 3: "unsure", 4: "disagree", 5: "disagree"},
                {"agree": "You believe your state runs fair and accurate elections.",
                 "unsure": "You are unsure whether your state runs fair and accurate elections.",
                 "disagree": "You doubt that your state runs fair and accurate elections."},
                ("elections-voting",)),
    ProfileItem("trust_state", "CC24_424", {1: "trust", 2: "trust", 3: "distrust", 8: "distrust"},
                {"trust": "You trust your state government to handle the state's problems.",
                 "distrust": "You have little trust in your state government to handle the state's "
                             "problems."},
                ("government-admin", "elections-voting", "economy", "other")),
    ProfileItem("trust_federal", "CC24_423", {1: "trust", 2: "trust", 3: "distrust", 8: "distrust"},
                {"trust": "You trust the federal government to handle the nation's problems.",
                 "distrust": "You have little trust in the federal government to handle the nation's "
                             "problems."},
                ("government-admin",)),
)

# Profile items: always described, in this order, in the "About you" block.
PROFILE: tuple[ProfileItem, ...] = (
    ProfileItem("ideology", "ideo5", {1: "very liberal", 2: "liberal", 3: "moderate",
                                      4: "conservative", 5: "very conservative", 6: "not sure"},
                {"very liberal": "Politically, you describe yourself as very liberal.",
                 "liberal": "Politically, you describe yourself as liberal.",
                 "moderate": "Politically, you describe yourself as moderate.",
                 "conservative": "Politically, you describe yourself as conservative.",
                 "very conservative": "Politically, you describe yourself as very conservative.",
                 "not sure": "You don't think of yourself as liberal or conservative."}),
    ProfileItem("vote2024", "CC24_410", {1: "harris", 2: "trump", 3: "other", 4: "other", 5: "other",
                                         6: "other", 8: "other", 9: "none"},
                {"harris": "In the last presidential election you voted for Kamala Harris.",
                 "trump": "In the last presidential election you voted for Donald Trump.",
                 "other": "In the last presidential election you voted for a third-party candidate.",
                 "none": "In the last presidential election you didn't vote for president."}),
    ProfileItem("religion", "pew_religimp", {1: "very", 2: "somewhat", 3: "not", 4: "not"},
                {"very": "Religion is very important in your life.",
                 "somewhat": "Religion is somewhat important in your life.",
                 "not": "Religion is not very important in your life."}),
    ProfileItem("place", "urbancity", {1: "city", 2: "suburb", 3: "town", 4: "rural"},
                {"city": "You live in a city.", "suburb": "You live in a suburb.",
                 "town": "You live in a small town.", "rural": "You live in a rural area."}),
    ProfileItem("children", "child18", {1: "yes", 2: "no"},
                {"yes": "You have children under eighteen.", "no": ""}),
    ProfileItem("income", "faminc_new",
                {**{c: "under30" for c in (1, 2, 3)}, **{c: "30to60" for c in (4, 5, 6)},
                 **{c: "60to100" for c in (7, 8, 9)}, **{c: "100to150" for c in (10, 11, 12)},
                 **{c: "over150" for c in (13, 14, 15, 16)}},
                {"under30": "Your household's income is under thirty thousand dollars a year.",
                 "30to60": "Your household's income is between thirty and sixty thousand dollars a year.",
                 "60to100": "Your household's income is between sixty and a hundred thousand dollars "
                            "a year.",
                 "100to150": "Your household's income is between a hundred and a hundred and fifty "
                             "thousand dollars a year.",
                 "over150": "Your household's income is over a hundred and fifty thousand dollars "
                            "a year."}),
    ProfileItem("union", "union", {1: "member", 2: "former", 3: "never"},
                {"member": "You are a union member.", "former": "You used to be a union member.",
                 "never": ""}),
    ProfileItem("home", "ownhome", {1: "own", 2: "rent", 3: "other"},
                {"own": "You own your home.", "rent": "You rent your home.", "other": ""}),
)

ALL_ITEMS: tuple[ProfileItem, ...] = PROFILE + ITEMS
BY_KEY = {it.key: it for it in ALL_ITEMS}

# ADR-005 B2: which views a measure's topic (the eligible list's label) shows.
TOPIC_ITEMS: dict[str, tuple[str, ...]] = {
    "abortion": ("abortion_choice", "abortion_limited", "abortion_ban", "abortion_access",
                 "abortion_pills_mail"),
    "climate-energy": ("epa_co2", "renewables_share", "epa_enforcement", "more_fossil", "halt_leases"),
    "criminal-justice": ("more_police", "fewer_police", "spend_police"),
    "drug-policy": (),
    "economy": ("spend_infrastructure", "spend_welfare", "trust_state"),
    "education": ("spend_education", "school_vouchers", "pronoun_consent"),
    "elections-voting": ("elections_fair", "state_elections_fair", "trust_state"),
    "firearms": ("assault_rifle_ban", "concealed_carry_easier", "background_checks"),
    "government-admin": ("trust_state", "trust_federal", "spend_infrastructure"),
    "healthcare": ("expand_medicaid", "medicaid_work", "repeal_aca", "spend_health"),
    "housing": ("relax_zoning", "housing_incentives"),
    "immigration": ("legal_status", "border_patrols", "border_wall", "dreamers", "deny_asylum"),
    "labor-wages": ("spend_welfare",),
    "LGBT": ("same_sex_marriage", "trans_surgery_minors", "pronoun_consent"),
    "taxes": ("extend_tax_cuts", "corporate_tax", "tax_high_earners", "spend_education", "spend_welfare"),
    "other": ("trust_state", "spend_infrastructure"),
}


# ---------- fitting ----------

def encode(df: pd.DataFrame, items: tuple[ProfileItem, ...] = ALL_ITEMS) -> np.ndarray:
    """Respondents x items matrix of category indices (-1 = missing)."""
    out = np.full((len(df), len(items)), -1, dtype=np.int64)
    for j, it in enumerate(items):
        cats = {c: i for i, c in enumerate(it.categories)}
        codes = pd.to_numeric(df[it.var], errors="coerce")
        out[:, j] = codes.map(lambda v, it=it, cats=cats: cats.get(it.codes.get(int(v)), -1)
                              if pd.notna(v) else -1).to_numpy()
    return out


@dataclass
class LatentModel:
    k: int
    pi: np.ndarray                        # (k,)
    theta: list[np.ndarray]               # per item: (k, n_categories)
    loglik: float
    bic: dict[int, float] = field(default_factory=dict)
    n: int = 0


def _onehot(x: np.ndarray, n_cats: list[int]) -> tuple[np.ndarray, list[slice]]:
    """One column per (item, category); a missing answer leaves its item's
    columns at zero, so it drops out of every likelihood term."""
    offsets = np.concatenate([[0], np.cumsum(n_cats)])
    o = np.zeros((len(x), int(offsets[-1])))
    for j in range(x.shape[1]):
        obs = x[:, j] >= 0
        o[np.nonzero(obs)[0], offsets[j] + x[obs, j]] = 1.0
    return o, [slice(int(offsets[j]), int(offsets[j + 1])) for j in range(len(n_cats))]


def _theta_from(num: np.ndarray, slices: list[slice]) -> list[np.ndarray]:
    out = []
    for s in slices:
        t = num[:, s] + 1e-3
        out.append(t / t.sum(axis=1, keepdims=True))
    return out


def fit_em(x: np.ndarray, w: np.ndarray, k: int, seed: int, n_cats: list[int],
           max_iter: int = 1000, tol: float = 1e-8) -> LatentModel:
    """Weighted EM for a latent-class model with missing answers (-1), which
    simply leave the likelihood. Weights are rescaled to sum to n."""
    n = len(x)
    w = w * (n / w.sum())
    o, slices = _onehot(x, n_cats)
    rng = np.random.default_rng(seed)
    resp = rng.dirichlet(np.ones(k), size=n)
    prev, ll = -np.inf, -np.inf
    pi, theta = np.full(k, 1 / k), []
    for _ in range(max_iter):
        wr = resp * w[:, None]
        pi = wr.sum(axis=0) / w.sum()
        theta = _theta_from(wr.T @ o, slices)
        logp = np.log(pi)[None, :] + o @ np.log(np.hstack(theta)).T
        mx = logp.max(axis=1, keepdims=True)
        ll_i = mx[:, 0] + np.log(np.exp(logp - mx).sum(axis=1))
        resp = np.exp(logp - ll_i[:, None])
        ll = float((w * ll_i).sum())
        if ll - prev < tol * abs(ll):
            break
        prev = ll
    return LatentModel(k=k, pi=pi, theta=theta, loglik=ll, n=n)


def n_params(k: int, n_cats: list[int]) -> int:
    return (k - 1) + k * sum(c - 1 for c in n_cats)


def select_model(x: np.ndarray, w: np.ndarray, n_cats: list[int], k_range=K_RANGE,
                 seeds=SEEDS) -> LatentModel:
    """Fit every K in k_range (best of the seeds) and keep the lowest BIC."""
    best: LatentModel | None = None
    bic: dict[int, float] = {}
    for k in k_range:
        fits = [fit_em(x, w, k, s, n_cats) for s in seeds]
        top = max(fits, key=lambda f: f.loglik)
        bic[k] = -2 * top.loglik + n_params(k, n_cats) * math.log(len(x))
        if best is None or bic[k] < bic[best.k]:
            best = top
    assert best is not None
    best.bic = bic
    return best


def posteriors(model: LatentModel, x: np.ndarray) -> np.ndarray:
    o, _ = _onehot(x, [th.shape[1] for th in model.theta])
    logp = np.log(model.pi)[None, :] + o @ np.log(np.hstack(model.theta)).T
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


def class_given_cell(model: LatentModel, x: np.ndarray, w: np.ndarray, cells: pd.DataFrame,
                     shrink: float = CELL_SHRINK) -> dict[tuple[str, str, str, str], np.ndarray]:
    """P(class | party, age band, education, race) for every cell, shrunk
    toward P(class | party, race), which is shrunk toward P(class | party)."""
    post = posteriors(model, x) * (w * (len(w) / w.sum()))[:, None]
    frame = cells.reset_index(drop=True)

    def total(mask) -> tuple[np.ndarray, float]:
        return post[mask].sum(axis=0), float((w * (len(w) / w.sum()))[mask].sum())

    overall = post.sum(axis=0) / post.sum()
    out = {}
    for party in PARTIES:
        sp, np_ = total((frame["party_id"] == party).to_numpy())
        p_party = (sp + shrink * overall) / (np_ + shrink)
        for race in RACES:
            sr, nr = total(((frame["party_id"] == party) & (frame["race_eth"] == race)).to_numpy())
            p_race = (sr + shrink * p_party) / (nr + shrink)
            for age in AGES:
                for edu in EDUCATIONS:
                    mask = ((frame["party_id"] == party) & (frame["race_eth"] == race)
                            & (frame["age_band"] == age) & (frame["education"] == edu)).to_numpy()
                    sc, nc = total(mask)
                    p = (sc + shrink * p_race) / (nc + shrink)
                    out[(party, age, edu, race)] = p / p.sum()
    return out


def party_theta(model: LatentModel, x: np.ndarray, w: np.ndarray, party: pd.Series,
                shrink: float = CELL_SHRINK) -> dict[str, list[np.ndarray]]:
    """P(item | class, party): each class's answers within each party, shrunk
    toward the class's overall answers. Items depend on class alone in the fit,
    so a mixed-party class would give some Democrats a Trump vote; this keeps
    every party's draws on its own observed mix (ADR-005 B2)."""
    post = posteriors(model, x) * (w * (len(w) / w.sum()))[:, None]
    o, slices = _onehot(x, [th.shape[1] for th in model.theta])
    out = {}
    for p in PARTIES:
        m = (party.reset_index(drop=True) == p).to_numpy()
        num = post[m].T @ o[m]
        thetas = []
        for j, s in enumerate(slices):
            seen = num[:, s].sum(axis=1, keepdims=True)
            t = (num[:, s] + shrink * model.theta[j]) / (seen + shrink)
            thetas.append(t / t.sum(axis=1, keepdims=True))
        out[p] = thetas
    return out


# ---------- drawing and text ----------

def _uniform(persona_id: str, what: str) -> float:
    return (stable_hash(f"{persona_id}|latent|{what}") + 0.5) / 2**32


def _pick(probs: np.ndarray, u: float) -> int:
    return int(min(np.searchsorted(np.cumsum(probs), u), len(probs) - 1))


def draw_profile(persona_id: str, cell: tuple[str, str, str, str], cell_probs: dict,
                 theta: dict[str, dict[str, np.ndarray]]) -> dict[str, str]:
    """A persona's class and one category per item, seeded by its id only.
    theta is {party: {item key: (k, categories) array}}; the cell's party picks it."""
    probs = cell_probs[cell]
    k = _pick(probs, _uniform(persona_id, "class"))
    party_theta_ = theta[cell[0]]
    out = {"class": str(k)}
    for it in ALL_ITEMS:
        out[it.key] = it.categories[_pick(party_theta_[it.key][k], _uniform(persona_id, it.key))]
    return out


def topic_views(profile: dict[str, str], topic: str | None) -> list[str]:
    """The sentences for the views a measure's topic shows."""
    lines = []
    for key in TOPIC_ITEMS.get(topic or "", ()):
        text = BY_KEY[key].phrases.get(profile.get(key, ""), "")
        if text:
            lines.append(text)
    return lines


def profile_sentences(profile: dict[str, str]) -> list[str]:
    return [s for it in PROFILE if (s := it.phrases.get(profile.get(it.key, ""), ""))]


def model_to_json(model: LatentModel, cell_probs: dict, by_party: dict[str, list[np.ndarray]]) -> str:
    """The frozen model: classes, P(item | class, party) and cell probabilities."""
    return json.dumps({
        "version": LATENT_VERSION, "k": model.k, "pi": model.pi.round(10).tolist(),
        "bic": {str(k): round(v, 3) for k, v in model.bic.items()}, "n": model.n,
        "theta": {p: {it.key: t.round(10).tolist() for it, t in zip(ALL_ITEMS, ths, strict=True)}
                  for p, ths in by_party.items()},
        "cells": {"|".join(c): p.round(10).tolist() for c, p in sorted(cell_probs.items())},
    }, sort_keys=True)


def model_from_json(text: str) -> tuple[dict[tuple[str, ...], np.ndarray], dict[str, dict[str, np.ndarray]]]:
    d = json.loads(text)
    cells = {tuple(c.split("|")): np.array(p) for c, p in d["cells"].items()}
    theta = {p: {key: np.array(t) for key, t in items.items()} for p, items in d["theta"].items()}
    return cells, theta

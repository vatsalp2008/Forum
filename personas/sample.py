"""Stratified persona sampling with k-anonymity enforcement.

Population pipeline (ADR-002; methodology §3):

1. **Scope**: one state, or NATIONAL (every loaded state, population-weighted).
2. **Citizens only** (the default): ACS CIT != 5. Ballot measures are decided
   by citizens, so non-citizen residents are not part of the population.
3. **k-anonymity by merging**: the sampler never draws from a cell with fewer
   than K_ANONYMITY_MIN source records. Thin cells are *merged*, not dropped:
   every PUMA-level cell below the threshold is pooled with the other thin
   cells sharing its demographic combination into one statewide cell
   (location generalized to STATEWIDE_PUMA). Only combinations still below the
   threshold after pooling are refused.
   Why merge: dropping thin cells is not demographically neutral. Rare
   combinations are disproportionately minority residents, so dropping them
   removed 77% of Black and 47% of Hispanic Washingtonians but 8% of white
   ones (persona pool 81% white vs 69% true). Merging recovers all but ~0.06%
   of the population while keeping k>=5 on every combination a persona reveals.
4. **Likely voters** (optional; on for backtests): each cell's weight is
   multiplied by its validated turnout propensity (CCES 2018), so the room
   resembles the electorate instead of all adults.
5. **Party ID**: drawn from the national ANES P(party | age x education x
   race), raked per state so each state's adult-citizen pool matches that
   state's own party balance (CCES). Uncalibrated, a Washington pool came out
   more Republican than Democratic.
6. **Issue priors**: ANES + CCES cross-tabs for (party x education x age),
   blended by cell size (the v0.1 scalars, kept for the v0.1-item baseline).
7. **Attitudes** (v0.2, ADR-003): each persona draws its own views on the
   personas/items.py concepts from its cell's weighted answer shares, using
   stable_hash draws that never touch the sampling generator, so the same seed
   still gives the same people.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict

import duckdb
import numpy as np

from personas.db import get_item_priors_versions, get_source_versions
from personas.items import (
    ATTITUDE_ITEMS_VERSION,
    IDEOLOGY_ITEM,
    IDEOLOGY_LEVELS,
    IDEOLOGY_SOURCE,
    LEVELS,
    MIN_CELL_RESPONDENTS,
    TOPICS,
    choose_level,
    concepts_for,
    unit_draw,
)
from personas.schema import (
    STATEWIDE_PUMA,
    Attitude,
    DemographicSkeleton,
    IssuePriors,
    ItemShare,
    Persona,
    PopulationSpec,
)

K_ANONYMITY_MIN = 5

# Sentinel population scope: sample across ALL loaded states, population-weighted.
# ACS person weights (person_weight) are national population weights, so weighted
# sampling over the union of states is population-proportional without any
# per-state renormalization.
NATIONAL = "US"

PARTIES = ("dem", "ind", "rep")

# Column order of a sampling-pool row.
_POOL_COLS = ("state", "puma", "age_band", "sex", "race_eth", "education",
              "income_band", "person_weight", "record_count")
# Indices into a pool row.
_STATE, _AGE, _RACE, _EDU, _WEIGHT, _COUNT = 0, 2, 4, 5, 7, 8


def _is_national(state: str) -> bool:
    return state.upper() in (NATIONAL, "*")


def _scope(state: str, citizen_only: bool) -> tuple[str, list]:
    """SQL WHERE clause + params restricting acs_skeleton to the population."""
    clauses: list[str] = []
    params: list = []
    if not _is_national(state):
        clauses.append("state = ?")
        params.append(state)
    if citizen_only:
        clauses.append("citizen")
    return (" AND ".join(clauses) or "TRUE"), params


def _require_citizenship_recorded(con: duckdb.DuckDBPyConnection, state: str) -> None:
    """Fail loudly on libraries built before citizenship was recorded."""
    where, params = _scope(state, citizen_only=False)
    n_null = con.execute(
        f"SELECT COUNT(*) FROM acs_skeleton WHERE {where} AND citizen IS NULL", params
    ).fetchone()[0]
    if n_null:
        raise RuntimeError(
            f"This persona library was built before citizenship was recorded "
            f"({n_null:,} ACS cells lack it), so a citizens-only population cannot "
            f"be drawn. Rebuild it: `forum personas build --state <ST> --cces` "
            f"(or `--national --cces`)."
        )


def build_sampling_pool(
    con: duckdb.DuckDBPyConnection, state: str, citizen_only: bool = True
) -> list[tuple]:
    """Return the k-anonymous sampling cells for a state (or NATIONAL).

    Cells with >= K_ANONYMITY_MIN records are kept at PUMA level. Thinner
    cells are pooled per (state x demographic combination) into a statewide
    cell, which is kept only if the pool reaches the threshold. Citizenship is
    a filter, not a revealed attribute, so cells are aggregated over it. The
    result is ordered so that seeded sampling over it is deterministic.
    """
    if citizen_only:
        _require_citizenship_recorded(con, state)
    where, params = _scope(state, citizen_only)
    sql = f"""
    WITH base AS (
        SELECT state, puma, age_band, sex, race_eth, education, income_band,
               SUM(person_weight) AS person_weight, SUM(record_count) AS record_count
        FROM acs_skeleton
        WHERE {where}
        GROUP BY state, puma, age_band, sex, race_eth, education, income_band
    ),
    merged AS (
        SELECT state, '{STATEWIDE_PUMA}' AS puma, age_band, sex, race_eth, education, income_band,
               SUM(person_weight) AS person_weight, SUM(record_count) AS record_count
        FROM base
        WHERE record_count < ?
        GROUP BY state, age_band, sex, race_eth, education, income_band
    )
    SELECT {", ".join(_POOL_COLS)} FROM base WHERE record_count >= ?
    UNION ALL
    SELECT {", ".join(_POOL_COLS)} FROM merged WHERE record_count >= ?
    ORDER BY state, puma, age_band, sex, race_eth, education, income_band
    """
    k = K_ANONYMITY_MIN
    pool = con.execute(sql, params + [k, k, k]).fetchall()
    _assert_k_anonymous(pool)
    return pool


def _assert_k_anonymous(pool: list[tuple]) -> None:
    """Hard privacy guarantee (ADR-002): refuse to sample from any thin cell."""
    thin = [row for row in pool if row[_COUNT] < K_ANONYMITY_MIN]
    if thin:
        raise RuntimeError(
            f"k-anonymity violation: {len(thin)} sampling cell(s) have fewer than "
            f"{K_ANONYMITY_MIN} source records. Refusing to sample."
        )


def sampling_coverage(
    con: duckdb.DuckDBPyConnection, state: str, citizen_only: bool = True
) -> float:
    """Share of the population's weight that is sampleable after merging.

    The remainder is the weight of demographic combinations too rare to
    sample even statewide (refused to protect privacy).
    """
    pool = build_sampling_pool(con, state, citizen_only)
    where, params = _scope(state, citizen_only)
    total = con.execute(
        f"SELECT SUM(person_weight) FROM acs_skeleton WHERE {where}", params
    ).fetchone()[0]
    if not total:
        return 0.0
    return float(sum(row[_WEIGHT] for row in pool) / total)


def _persona_id(
    skeleton: DemographicSkeleton, seed: int, source_versions: dict, draw_index: int
) -> str:
    # draw_index makes ids unique within a sample: cells are drawn with
    # replacement, and two draws from one cell are two different personas
    # (votes, speaking turns, and pre/post matching are all keyed by id).
    payload = json.dumps(
        {
            "skeleton": skeleton.model_dump(),
            "seed": seed,
            "draw": draw_index,
            "sources": source_versions,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


# ---------- party ID: national conditional, calibrated per state ----------

def _load_party_distribution(con: duckdb.DuckDBPyConnection) -> dict[tuple, np.ndarray]:
    rows = con.execute(
        "SELECT age_band, education, race_eth, p_dem, p_ind, p_rep FROM party_id_distribution"
    ).fetchall()
    return {(a, e, r): np.array([d, i, p], dtype=float) for a, e, r, d, i, p in rows}


def _load_party_targets(con: duckdb.DuckDBPyConnection) -> dict[str, np.ndarray]:
    rows = con.execute(
        "SELECT state, p_dem, p_ind, p_rep FROM party_state_targets"
    ).fetchall()
    return {s: np.array([d, i, r], dtype=float) for s, d, i, r in rows}


def _load_latent(con: duckdb.DuckDBPyConnection):
    """ADR-005 B2 latent-class model (cells, item probabilities), or None if the
    library was built without one."""
    from personas import latent
    try:
        row = con.execute("SELECT model_json FROM latent_model WHERE version = ?",
                          [latent.LATENT_VERSION]).fetchone()
    except duckdb.CatalogException:
        return None
    return latent.model_from_json(row[0]) if row else None


def _load_voter_targets(con: duckdb.DuckDBPyConnection) -> dict[str, np.ndarray]:
    """ADR-005 B1 likely-voter party targets; {} if the library has none."""
    try:
        rows = con.execute("SELECT state, p_dem, p_ind, p_rep FROM party_voter_targets").fetchall()
    except duckdb.CatalogException:
        return {}
    return {s: np.array([d, i, r], dtype=float) for s, d, i, r in rows}


def _party_probs(dist: dict, age: str, edu: str, race: str) -> np.ndarray:
    """National P(party | age, education, race).

    Every stored row rests on >= PARTY_CELL_MIN respondents: anes_loader backs
    thin race cells off to their (age x education) marginal and records the
    race-cell count in cell_n for transparency only. So a row is used whenever
    it exists. (The sampler used to treat cell_n < 5 as missing and draw party
    uniformly, discarding the valid backoff estimate.) Only a demographic with
    no row at all falls back to uniform.
    """
    q = dist.get((age, edu, race))
    if q is None or q.sum() <= 0:
        return np.full(3, 1.0 / 3.0)
    return q / q.sum()


def _normalize_rows(m: np.ndarray) -> np.ndarray:
    sums = m.sum(axis=1, keepdims=True)
    return np.divide(m, sums, out=np.full_like(m, 1.0 / m.shape[1]), where=sums > 0)


def rake_party_factors(
    group_weights: dict[tuple, float],
    dist: dict,
    target: np.ndarray,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> np.ndarray:
    """Per-party multipliers that make a state's weighted party mix hit target.

    Iterative proportional fitting on the (demographic group x party) table
    W_g * P(party | g): each group's party probabilities stay normalized while
    the party columns are scaled until the population-weighted party shares
    equal the state target. Demographic gradients from the national survey are
    preserved; only the state's overall partisan level shifts.

    group_weights maps (age_band, education, race_eth) -> population weight.
    """
    keys = list(group_weights)
    if not keys:
        return np.ones(3)
    weights = np.array([group_weights[k] for k in keys], dtype=float)
    q = np.vstack([_party_probs(dist, *k) for k in keys])
    target = np.asarray(target, dtype=float) / np.sum(target)
    f = np.ones(3)
    for _ in range(max_iter):
        adj = _normalize_rows(q * f)
        m = (weights[:, None] * adj).sum(axis=0) / weights.sum()
        if np.max(np.abs(m - target)) < tol:
            break
        f = f * np.divide(target, m, out=np.ones(3), where=m > 0)
        f = f / f.sum()
    return f


def _state_party_factors(
    pool: list[tuple], indices: np.ndarray, dist: dict, targets: dict[str, np.ndarray],
    weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Raking factors for every drawn state that has a party target.

    Calibrated on the pool weights the targets describe: the adult-citizen
    weights for adult-citizen targets (the default), or the turnout-weighted
    weights for likely-voter targets (ADR-005 B1), so the drawn electorate,
    not the adult population, ends up with the target's party mix.
    """
    states = {pool[i][_STATE] for i in indices} & set(targets)
    groups: dict[str, dict] = {s: defaultdict(float) for s in states}
    for j, row in enumerate(pool):
        if row[_STATE] in groups:
            w = row[_WEIGHT] if weights is None else weights[j]
            groups[row[_STATE]][(row[_AGE], row[_EDU], row[_RACE])] += w
    return {s: rake_party_factors(groups[s], dist, targets[s]) for s in states}


def _draw_party_id(
    dist: dict,
    factors: np.ndarray | None,
    age_band: str,
    education: str,
    race_eth: str,
    rng: np.random.Generator,
) -> str:
    p = _party_probs(dist, age_band, education, race_eth)
    if factors is not None:
        p = p * factors
        p = p / p.sum() if p.sum() > 0 else np.full(3, 1.0 / 3.0)
    return str(rng.choice(PARTIES, p=p))


# ---------- turnout ----------

def _load_turnout(con: duckdb.DuckDBPyConnection) -> dict[tuple, float]:
    rows = con.execute(
        "SELECT age_band, education, race_eth, p_vote FROM turnout_propensity"
    ).fetchall()
    return {(a, e, r): float(p) for a, e, r, p in rows}


def _turnout_multipliers(con: duckdb.DuckDBPyConnection, pool: list[tuple]) -> np.ndarray:
    turnout = _load_turnout(con)
    if not turnout:
        raise RuntimeError(
            "likely_voters=True needs the CCES validated-turnout table, which is empty. "
            "Run `forum personas build --cces` (requires the CCES 2018 file)."
        )
    fallback = float(np.mean(list(turnout.values())))
    return np.array(
        [turnout.get((r[_AGE], r[_EDU], r[_RACE]), fallback) for r in pool], dtype=float
    )


# Issue-prior sources, blended at sample time. Add new survey tables here;
# each must share anes_priors' schema (see personas/db.py).
PRIOR_SOURCE_TABLES = ("anes_priors", "cces_priors")


def _lookup_priors(
    con: duckdb.DuckDBPyConnection,
    party_id: str,
    education: str,
    age_band: str,
) -> IssuePriors:
    """Blend issue priors across all sources for this cell (cell-N weighted).

    Each source contributes its (climate, gun, tax, ideology) values weighted
    by its cell sample size, so larger surveys pull the estimate proportionally.
    Sources whose cell is missing or below k-anonymity are skipped. If no source
    has a valid cell, degrade to marginal 0.5 priors.
    """
    contributions: list[tuple[tuple[float, float, float, float], int]] = []
    for table in PRIOR_SOURCE_TABLES:
        row = con.execute(
            f"""
            SELECT p_climate_action_support, p_gun_restriction_support,
                   p_tax_on_rich_support, ideology_score, cell_n
            FROM {table}
            WHERE party_id = ? AND education = ? AND age_band = ?
            """,
            [party_id, education, age_band],
        ).fetchone()
        if row is not None and row[4] >= K_ANONYMITY_MIN:
            contributions.append((row[:4], int(row[4])))

    if not contributions:
        # graceful degradation: marginal-only priors.
        return IssuePriors(
            party_id=party_id,  # type: ignore[arg-type]
            p_climate_action_support=0.5,
            p_gun_restriction_support=0.5,
            p_tax_on_rich_support=0.5,
            ideology_score=0.0,
        )

    total_n = sum(n for _, n in contributions)
    blended = [
        sum(vals[i] * n for vals, n in contributions) / total_n
        for i in range(4)
    ]
    return IssuePriors(
        party_id=party_id,  # type: ignore[arg-type]
        p_climate_action_support=blended[0],
        p_gun_restriction_support=blended[1],
        p_tax_on_rich_support=blended[2],
        ideology_score=blended[3],
    )


# ---------- attitudes (v0.2, ADR-003) ----------

ItemTable = dict[tuple[str, str, str, str, str], tuple[dict[str, float], int]]


def load_item_table(con: duckdb.DuckDBPyConnection) -> ItemTable:
    """item_priors keyed by (item, source, party, education, age_band).

    Empty when the library holds no items, or items built with another
    ATTITUDE_ITEMS_VERSION; personas then get no attitudes, and live runs
    refuse them (require_attitudes).
    """
    versions = get_item_priors_versions(con)
    if not versions or any(v != ATTITUDE_ITEMS_VERSION for v in versions.values()):
        return {}
    table: ItemTable = {}
    for item, source, party, edu, age, level, share, n in con.execute(
        "SELECT item, source, party_id, education, age_band, level, share, n FROM item_priors"
    ).fetchall():
        dist, _ = table.setdefault((item, source, party, edu, age), ({}, int(n)))
        dist[level] = float(share)
    return table


def item_distribution(table: ItemTable, item: str, sources, party: str, edu: str,
                      age: str) -> dict[str, float] | None:
    """Answer distribution of one concept for a cell, blended across its
    sources by respondent count; a thin or missing cell uses the source's
    party-level row."""
    parts = []
    for src in sources:
        cell = table.get((item, src.tag, party, edu, age))
        if cell is None or cell[1] < MIN_CELL_RESPONDENTS:
            cell = table.get((item, src.tag, party, "*", "*"))
        if cell is not None:
            parts.append(cell)
    if not parts:
        return None
    total = sum(n for _, n in parts)
    blended: dict[str, float] = defaultdict(float)
    for dist, n in parts:
        for level, share in dist.items():
            blended[level] += share * n / total
    return dict(blended)


def _clamp(x: float) -> float:
    return min(1.0, max(0.0, x))


def draw_attitudes(table: ItemTable, persona_id: str, party: str, edu: str,
                   age: str) -> tuple[tuple[Attitude, ...], tuple[ItemShare, ...]]:
    """A persona's drawn views and its cell's answer shares (ADR-003 A3).

    One number per topic is read through every concept of that topic, so the
    views are coherent; ideology has its own number.
    """
    attitudes: list[Attitude] = []
    shares: list[ItemShare] = []
    for topic in TOPICS:
        u = unit_draw(persona_id, topic)
        for concept in concepts_for(topic):
            dist = item_distribution(table, concept.id, concept.sources, party, edu, age)
            if dist is None:
                continue
            attitudes.append(Attitude(topic=topic, item=concept.id,
                                      level=choose_level(u, dist, LEVELS)))
            shares.append(ItemShare(item=concept.id, topic=topic,
                                    support=_clamp(dist.get("support", 0.0)),
                                    neither=_clamp(dist.get("neither", 0.0)),
                                    oppose=_clamp(dist.get("oppose", 0.0))))
    ideology = item_distribution(table, IDEOLOGY_ITEM, (IDEOLOGY_SOURCE,), party, edu, age)
    if ideology is not None:
        attitudes.append(Attitude(
            topic=IDEOLOGY_ITEM, item=IDEOLOGY_ITEM,
            level=choose_level(unit_draw(persona_id, IDEOLOGY_ITEM), ideology, IDEOLOGY_LEVELS)))
    return tuple(attitudes), tuple(shares)


# Stand-in answer shares for stub personas (pipeline tests only, never live).
_STUB_SUPPORT = {"dem": 0.75, "ind": 0.5, "rep": 0.3}
_STUB_IDEOLOGY = {
    "dem": {"very liberal": 0.2, "liberal": 0.4, "moderate": 0.3, "conservative": 0.1},
    "ind": {"liberal": 0.2, "moderate": 0.6, "conservative": 0.2},
    "rep": {"liberal": 0.1, "moderate": 0.3, "conservative": 0.4, "very conservative": 0.2},
}


def stub_attitudes(persona_id: str, party: str) -> tuple[tuple[Attitude, ...], tuple[ItemShare, ...]]:
    """Attitudes for fabricated stub personas, from fixed party-level shares."""
    table: ItemTable = {}
    for topic in TOPICS:
        for concept in concepts_for(topic):
            for src in concept.sources:
                p = _STUB_SUPPORT[party]
                table[(concept.id, src.tag, party, "*", "*")] = ({"support": p, "oppose": 1 - p}, 100)
    table[(IDEOLOGY_ITEM, IDEOLOGY_SOURCE.tag, party, "*", "*")] = (_STUB_IDEOLOGY[party], 100)
    return draw_attitudes(table, persona_id, party, "stub", "stub")


def require_attitudes(personas: list[Persona]) -> None:
    """Live runs need v0.2 personas: refuse a library built without items."""
    if any(not p.attitudes for p in personas):
        raise RuntimeError(
            "Persona library has no v0.2 attitude items (or items built with another "
            f"version than {ATTITUDE_ITEMS_VERSION}). Rebuild them: "
            "`forum personas build --skip-acs --cces`."
        )


def sample_personas(
    con: duckdb.DuckDBPyConnection, spec: PopulationSpec
) -> list[Persona]:
    """Draw N personas under the population spec.

    Determinism: identical (spec, source_versions) => identical persona list.
    Privacy: no cell with record_count < K_ANONYMITY_MIN is sampled from.
    """
    source_versions = get_source_versions(con)
    if not source_versions:
        raise RuntimeError("No source versions recorded. Load ACS+ANES first.")

    national = _is_national(spec.state)
    pool = build_sampling_pool(con, spec.state, citizen_only=spec.citizen_only)
    if not pool:
        scope = "any loaded state" if national else f"state={spec.state}"
        raise RuntimeError(
            f"No ACS cells with k-anonymity >= {K_ANONYMITY_MIN} for {scope}. "
            f"Load ACS data first."
        )

    base_weights = np.array([row[_WEIGHT] for row in pool], dtype=float)
    draw_weights = base_weights
    if spec.likely_voters:
        draw_weights = base_weights * _turnout_multipliers(con, pool)

    rng = np.random.default_rng(spec.seed)
    indices = rng.choice(
        len(pool), size=spec.n, replace=True, p=draw_weights / draw_weights.sum()
    )

    dist = _load_party_distribution(con)
    voter_targets = _load_voter_targets(con) if spec.likely_voters else {}
    if voter_targets:
        # ADR-005 B1: rake after turnout weighting, to the electorate's party mix.
        factors = _state_party_factors(pool, indices, dist, voter_targets, weights=draw_weights)
    else:
        factors = _state_party_factors(pool, indices, dist, _load_party_targets(con))
    item_table = load_item_table(con)
    latent_model = _load_latent(con)

    personas: list[Persona] = []
    for draw_index, i in enumerate(indices):
        row = pool[i]
        skeleton = DemographicSkeleton(
            state=row[0], puma=row[1], age_band=row[2], sex=row[3],  # type: ignore[arg-type]
            race_eth=row[4], education=row[5], income_band=row[6],   # type: ignore[arg-type]
        )
        party_id = _draw_party_id(
            dist, factors.get(skeleton.state),
            skeleton.age_band, skeleton.education, skeleton.race_eth, rng,
        )
        priors = _lookup_priors(con, party_id, skeleton.education, skeleton.age_band)
        pid = _persona_id(skeleton, spec.seed, source_versions, draw_index)
        attitudes, shares = (
            draw_attitudes(item_table, pid, party_id, skeleton.education, skeleton.age_band)
            if item_table else ((), ())
        )
        if latent_model is not None:
            # ADR-005 B2: the persona's class and profile, seeded by its id alone.
            from personas import latent
            profile = latent.draw_profile(
                pid, (party_id, skeleton.age_band, skeleton.education, skeleton.race_eth), *latent_model)
            attitudes = tuple(attitudes) + tuple(
                Attitude(topic="latent", item=k, level=v) for k, v in profile.items())
        personas.append(
            Persona(
                persona_id=pid,
                demographics=skeleton,
                priors=priors.model_copy(update={"item_shares": shares}),
                sampling_seed=spec.seed,
                source_versions=source_versions,
                attitudes=attitudes,
            )
        )
    return personas

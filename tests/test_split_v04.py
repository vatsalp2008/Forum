"""The ADR-005 split is mechanical: same list in, same measures out, and the
spent and seen measures never reach the test set."""

import csv

import pytest

from backtest.select_test_set import _key
from backtest.split_v04 import ELIGIBLE, SEEN, is_citizen, split


def _rows(n_citizen, n_referral):
    rows = [{"state": f"S{i % 7}", "designation": f"Initiative {i}", "type": "citizen initiated statute",
             "description": "x", "topic": "t"} for i in range(n_citizen)]
    rows += [{"state": f"S{i % 5}", "designation": f"Amendment {i}",
              "type": "legislatively referred constitutional amendment", "description": "y", "topic": "t"}
             for i in range(n_referral)]
    return rows


def test_the_split_is_order_free_and_keeps_spent_and_seen_out_of_test():
    rows = _rows(40, 90)
    seen = frozenset({("S1", "Initiative 1"), ("S2", "Amendment 2")})
    parts = split(rows, seen=seen)
    assert split(list(reversed(rows)), seen=seen) == parts
    assert len(parts["dev_fresh"]) == 30 and sum(map(is_citizen, parts["dev_fresh"])) == 9
    test_keys = {_key(r) for r in parts["test"]}
    for group in ("spent", "seen", "dev_fresh"):
        assert not test_keys & {_key(r) for r in parts[group]}
    assert sum(len(v) for v in parts.values()) == len(rows)


def test_an_unknown_seen_measure_is_refused():
    with pytest.raises(ValueError, match="seen measures not in the eligible list"):
        split(_rows(20, 30), seen=frozenset({("ZZ", "Question 99")}))


def test_the_real_list_gives_44_development_and_108_test_measures():
    rows = list(csv.DictReader(open(ELIGIBLE, newline="")))
    parts = split(rows)
    assert len(parts["spent"]) == 12 and {_key(r) for r in parts["seen"]} == set(SEEN)
    assert len(parts["dev_fresh"]) == 30 and len(parts["test"]) == 108
    assert sum(map(is_citizen, parts["test"])) == 33


def test_measure_ids_are_unique_short_and_keep_the_existing_file_names():
    from backtest.split_v04 import measure_id_for
    rows = list(csv.DictReader(open(ELIGIBLE, newline="")))
    ids = [measure_id_for(r["state"], r["designation"]) for r in rows]
    assert len(set(ids)) == len(ids) == 152
    for st, des, want in [("CA", "Proposition 38", "ca_prop38"), ("WA", "Initiative Measure IL26-638", "wa_il26_638"),
                          ("MT", "CI-133", "mt_ci133"), ("SD", "Constitutional Amendment I", "sd_ca_i"),
                          ("OK", "State Question 844 (Legislative Referendum 378)", "ok_sq844"),
                          ("LA", "Amendment No. 3", "la_a3"), ("AK", "Ballot Measure No. 1 (23RCF2)", "ak_bm1")]:
        assert measure_id_for(st, des) == want

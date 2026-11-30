"""The ADR-004 test-set draw is mechanical: same list in, same measures out."""

from backtest.select_test_set import draw


def _rows(n_citizen, n_referral):
    rows = [{"state": f"S{i % 7}", "designation": f"Initiative {i}", "type": "citizen initiated statute",
             "description": "x"} for i in range(n_citizen)]
    rows += [{"state": f"S{i % 5}", "designation": f"Amendment {i}",
              "type": "legislatively referred constitutional amendment", "description": "y"}
             for i in range(n_referral)]
    return rows


def test_the_draw_is_8_citizen_and_4_referrals_and_does_not_depend_on_input_order():
    rows = _rows(20, 30)
    citizen, referral = draw(rows)
    assert len(citizen) == 8 and len(referral) == 4
    assert draw(list(reversed(rows))) == (citizen, referral)


def test_few_citizen_measures_are_all_taken_and_referrals_fill_to_twelve():
    citizen, referral = draw(_rows(5, 30))
    assert len(citizen) == 5 and len(referral) == 7


def test_a_short_list_is_taken_whole():
    citizen, referral = draw(_rows(3, 2))
    assert len(citizen) == 3 and len(referral) == 2

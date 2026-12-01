import math

import pytest

pytestmark = pytest.mark.fast


def test_map_state_swap_prior_and_mr3():
    from scripts.live_map_score import map_probability

    for a, b in [(0, 0), (8, 5), (12, 11), (12, 12), (15, 14), (15, 15), (18, 17)]:
        p = map_probability(a, b, .64, .57)
        assert p + map_probability(b, a, .36, .57) == pytest.approx(1)
    assert map_probability(0, 0, .64, .57) == pytest.approx(.64)
    assert map_probability(15, 15, .64, .57) == pytest.approx(.64)
    assert map_probability(10, 7, .5, .57) > map_probability(9, 7, .5, .57)
    assert map_probability(16, 14, .64, .57) == 1
    assert map_probability(12, 16, .64, .57) == 0
    for a, b in [(14, 8), (17, 14), (-1, 0), (1.5, 0), (True, 0)]:
        with pytest.raises(ValueError):
            map_probability(a, b, .64, .57)
    for prior in [0, 1, math.nan, math.inf]:
        with pytest.raises(ValueError):
            map_probability(1, 0, prior, .57)


def test_top60_comparison_only_pairs_observed_market():
    from app.match_workbench import paired_scores

    row = dict(eligible_primary=True, y=1, control_p=.5, candidate_p=.6, market_p=None)
    scores = paired_scores([row, dict(row, y=0, market_p=.25), dict(row, eligible_primary=False)])
    assert scores['all']['n'] == 2
    assert scores['market']['n'] == 1
    assert scores['market']['candidate'] == pytest.approx(-math.log(.4))
    assert scores['market']['market'] == pytest.approx(-math.log(.75))
    assert paired_scores([])['all'] == {'n': 0}


def test_clock_waits_for_real_wall_time():
    from scripts.top60_runtime import advancing_clock

    times = iter([10, 10, 11])
    clock = advancing_clock(lambda: next(times), wait=lambda: None)
    assert (clock(), clock()) == (10, 11)

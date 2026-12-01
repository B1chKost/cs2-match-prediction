from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from scripts.series_scoreline import Decision, Result

pytestmark = pytest.mark.fast


def test_vrs_updates_only_for_started_and_reported_matches_in_same_release():
    from reports.series_scoreline_20261127_v1.ranking_experiment import replay_release

    release = datetime(2026, 7, 8, tzinfo=UTC)
    at = release+timedelta(days=1)
    result = Result(41, 1, 2, 3, at, at+timedelta(hours=1), at+timedelta(hours=2), 2, 0)
    old = replace(result, match_id=42, start=release)
    unknown = replace(result, match_id=43, team_b=99)
    early = Decision(51, 1, 2, 3, result.available)
    later = replace(early, at=early.at+timedelta(seconds=1))
    reverse = replace(later, team_a=2, team_b=1)
    cold = replace(later, team_b=99)
    dates = [early, later, reverse, cold]
    points = {1: 1200, 2: 1200}
    actual = replay_release(points, release, [old, unknown, result], dates, 1., lambda t: t)
    assert actual == replay_release(points, release, [result], dates, 1., lambda t: t)
    assert actual[early].p == pytest.approx(.5)
    assert actual[later].p > .5 and actual[later].p+actual[reverse].p == pytest.approx(1)
    assert actual[later].last == result.available and actual[later].count_a == 1
    assert actual[cold].p is None
    # A fresh release supersedes evidence from games begun under the old release.
    reset = replay_release(points, at+timedelta(minutes=30), [result], [later], 1., lambda t: t)
    assert reset[later].p == pytest.approx(.5) and reset[later].count_a == 0


def test_vrs_late_settlement_uses_expectation_at_start():
    from reports.series_scoreline_20261127_v1.ranking_experiment import replay_release
    from scripts.series_bo_models import majority_link
    import numpy as np

    release = datetime(2026, 6, 3, tzinfo=UTC)
    first = release+timedelta(days=1)
    second = first+timedelta(minutes=10)
    # Both games start at equal strengths; B settles before the delayed win against C.
    a_c = Result(71, 1, 3, 1, first, second, first+timedelta(hours=3), 1, 0)
    a_b = Result(72, 1, 2, 1, second, second+timedelta(minutes=15), first+timedelta(hours=2), 0, 1)
    d = Decision(81, 1, 3, 1, first+timedelta(hours=4))
    got = replay_release({1: 1200, 2: 1200, 3: 1200}, release, [a_c, a_b], [d], 1., lambda t: t)[d]
    expected = majority_link(np.array([12/400]), np.array([1]))[0][0]
    assert got.p == pytest.approx(expected) and got.count_a == 2

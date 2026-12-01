import math

import pytest

from scripts.prematch_strength_adjustments import point_changes, round_specialization

pytestmark = pytest.mark.fast


def snapshot(date, a, b):
    return dict(nominal_date=f'2026-01-{date:02}T00:00Z',
                assumed_available_at=f'2026-01-{date+1:02}T00:00Z',
                teams={'a': {'points': a}, 'b': {'points': b}})


def test_points_only_after_release_and_symmetric_and_capped():
    old, current, future = snapshot(2, 100, 200), snapshot(10, 140, 180), snapshot(13, 900, 900)
    forecasts = [future, old, current]
    assert point_changes('a', 'b', '2026-01-14T00:00Z', forecasts) == (10, -5)
    assert point_changes('b', 'a', '2026-01-14T00:00Z', forecasts) == (-5, 10)
    assert point_changes('a', 'b', '2026-02-01T00:00Z', [current, old]) == (20, -10)
    assert point_changes('a', 'x', '2026-01-14T00:00Z', forecasts) == (0, 0)


def test_map_correction_respects_series_availability_and_cold_team():
    def row(identifier, name, scores, **extra):
        fields = dict(id=identifier, map_name=name, team_a='a', team_b='b', series_id=identifier,
                      source_kind='rlin_map', qc_passed=True, start='2026-04-01T08:00Z',
                      ended_at='2026-04-01T10:00Z', available_at='2026-04-01T12:00Z',
                      round_score=dict(zip(('a', 'b'), scores)), team_a_win=int(scores[0] > scores[1]))
        return dict(fields, **extra)
    target = dict(series_id='today', start='2026-05-01T10:00Z', team_a='a', team_b='b', map_name='de_a')
    eligible = [row('one', 'de_a', (13, 3)), row('two', 'de_b', (7, 13))]
    excluded = [row('today', 'de_a', (13, 1)), row('future', 'de_a', (13, 1), available_at=target['start']),
                row('late_end', 'de_a', (13, 1), ended_at=target['start']),
                row('bad', 'de_a', (13, 1), qc_passed=False)]
    delta, counts = round_specialization(target, eligible + excluded)
    general = (7 / 20 + 1) / 3
    specific = (13 / 16 + 10 * general) / 11
    assert delta == pytest.approx(2 * math.log((specific / (1-specific)) / (general / (1-general))))
    assert counts == (1, 1, 1, 1)
    assert round_specialization(dict(target, team_a='b', team_b='a'), eligible)[0] == pytest.approx(-delta)
    assert round_specialization(dict(target, team_a='unknown'), eligible)[0] == 0

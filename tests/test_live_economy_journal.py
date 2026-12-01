import pytest

from scripts import live_economy_journal as log
from scripts.live_map_economy import TeamEconomy

pytestmark = pytest.mark.fast

TARGET = dict(source_key='pandascore:42', start='2026-11-20T18:00:00Z', team_a=1, team_b=2)
PRIOR_AT = '2026-11-20T17:30:00Z'
BUY_AT = '2026-11-20T18:20:00Z'
FINAL_AT = '2026-11-20T18:54:00Z'
SIDES = [TeamEconomy(('AK-47',) * 5, (400,) * 5, 1400),
         TeamEconomy(('Glock-18',) * 5, (0,) * 5, 2900)]


def test_hand_entered_freeze_and_result_are_immutable_and_paired(tmp_path):
    study = log.EconomyStudy(tmp_path)
    study.record(TARGET, 'de_cache', PRIOR_AT, .55, (3, 3), SIDES, BUY_AT)
    with pytest.raises(ValueError, match='уже'):
        study.record(TARGET, 'de_cache', PRIOR_AT, .55, (4, 2), SIDES, BUY_AT)
    summary = study.summary()
    assert summary['pending_maps'] == 1
    assert summary['by_round'] == []
    study.settle(TARGET, 'de_cache', (13, 8), FINAL_AT)
    result = study.summary()
    assert result['pending_maps'] == 0
    assert result['by_round'][0]['round'] == 6
    assert result['by_round'][0]['maps'] == 1
    assert result['by_round'][0]['economy'] < result['by_round'][0]['score']
    with pytest.raises(ValueError, match='уже'):
        study.record(TARGET, 'de_cache', PRIOR_AT, .55, (6, 6), SIDES, '2026-11-20T19:01:00Z')


def test_rejects_poststart_prior_unknown_map_outcome_and_regressing_score(tmp_path):
    study = log.EconomyStudy(tmp_path)
    with pytest.raises(ValueError):
        study.record(TARGET, 'de_cache', BUY_AT, .55, (3, 3), SIDES, '2026-11-20T18:21:00Z')
    with pytest.raises(ValueError):
        study.settle(TARGET, 'de_cache', (13, 8), FINAL_AT)
    study.record(TARGET, 'de_cache', PRIOR_AT, .55, (5, 1), SIDES, BUY_AT)
    with pytest.raises(ValueError):
        study.record(TARGET, 'de_cache', PRIOR_AT, .55, (4, 8), SIDES, '2026-11-20T18:33:00Z')
    with pytest.raises(ValueError):
        study.settle(TARGET, 'de_cache', (12, 12), FINAL_AT)
    with pytest.raises(ValueError):
        study.settle(TARGET, 'de_cache', (13, 6), BUY_AT)


def test_conflicting_checkpoint_branch_cannot_be_settled(tmp_path):
    study = log.EconomyStudy(tmp_path)
    key = log.map_key(TARGET, 'de_cache')
    study.record(TARGET, 'de_cache', PRIOR_AT, .55, (3, 3), SIDES, BUY_AT)
    # A different session committed the next point after both sessions initially saw an empty map.
    record = study.read_points(key)[0]
    study.points.put(f'{key}:12', dict(record, score=[6, 6], prior=.65, observed_at='2026-11-20T18:30:00Z'))
    with pytest.raises(ValueError):
        study.settle(TARGET, 'de_cache', (13, 8), FINAL_AT)

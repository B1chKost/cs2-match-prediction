from copy import deepcopy

import pytest

from cs2_predictor.maps import map_specialization_features
from cs2_predictor.map_training import walk_forward_splits

pytestmark=pytest.mark.fast


def observation(key,day,win=1):
    return dict(id=key,series_id=key,team_a='A',team_b='B',team_a_win=win,map_name='de_nuke',
                start=f'2026-01-{day:02}T00:00:00Z',ended_at=f'2026-01-{day:02}T01:00:00Z',
                available_at=f'2026-01-{day:02}T02:00:00Z',source_kind='rlin_map')


def test_map_strength_swap_decay_and_no_future_or_self_leakage():
    target={**observation('target',20),'start':'2026-01-20T00:00:00Z'}
    history=[observation('old',1),observation('recent',18)]
    f=map_specialization_features(target,history)
    assert f['map_elo_diff']>0 and f['map_smooth_diff']>0
    assert f['map_effective_n_a']<f['map_observations_a']==2
    swapped={**target,'team_a':'B','team_b':'A'}
    g=map_specialization_features(swapped,history)
    for key in f:
        if key.endswith('_diff'):assert g[key]==pytest.approx(-f[key])
    assert map_specialization_features(target,history+[observation('target',2),observation('future',25)])==f
    late=deepcopy(history);late[0]['available_at']='2026-02-01T00:00:00Z'
    assert map_specialization_features(target,late)['map_observations_a']==1
    cold=map_specialization_features(target,[])
    assert cold['map_elo_diff']==cold['map_smooth_diff']==0


def test_walk_forward_purges_unavailable_labels_and_keeps_series_together():
    rows=[observation(str(i),i) for i in range(1,25)]
    rows[0]['available_at']='2026-02-01T00:00:00Z'
    rows[12]['available_at']='2026-02-01T00:00:00Z'
    rows.append({**rows[15],'id':'second-map'})
    folds=walk_forward_splits(rows,['2026-01-10T00:00:00Z','2026-01-15T00:00:00Z','2026-01-20T00:00:00Z'])
    assert len(folds)==2
    assert '13' not in {r['id'] for r in folds[0]['validation']}
    for f in folds:
        assert '1' not in {r['id'] for r in f['train']}
        assert not {r['series_id'] for r in f['train']}&{r['series_id'] for r in f['validation']}
        assert all(r['start']<'2026-01-20T00:00:00Z' for r in f['validation'])
    assert len([r for r in folds[1]['validation'] if r['series_id']=='16'])==2

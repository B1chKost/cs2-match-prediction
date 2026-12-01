"""New features preserve information, source time and probability symmetry."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cs2_predictor.features import build_features
from cs2_predictor.symmetric import RAW_COLUMNS
from scripts.native_baseline_models import NativeFeatures,swap_rich,rich_replay,convex_weights


def frame():
    data=pd.DataFrame({c:[np.nan,np.nan] for c in RAW_COLUMNS})
    data['elo_diff']=[-999.,999.]
    data['best_of']=[3,5]
    data['history_count']=[0,20]
    for key in ('wr5','wr10','wr20'):
        data[key+'_a']=[.8,.5]
        data[key+'_b']=[.6,.3]
    return data


@pytest.mark.fast
def test_native_side_levels_remain_distinguishable_and_missing_stays_nan():
    data=frame().assign(elo_diff=0,best_of=3,history_count=20)
    prep=NativeFeatures().fit(data)
    result=prep.transform(data)
    assert result.iloc[0].wr10_a!=result.iloc[1].wr10_a
    assert result.rest_a.isna().all()
    assert 'y' not in result and 'id' not in result
    pd.testing.assert_frame_equal(result,prep.transform(data[data.columns[::-1]]))
    pd.testing.assert_frame_equal(data,swap_rich(swap_rich(data)))
    with pytest.raises(ValueError,match='Infinite'):
        prep.transform(data.assign(rest_a=np.inf))


@pytest.mark.fast
def test_rich_swap_swaps_context_sides_and_signed_bt():
    data=frame().assign(history_total_a=2,history_total_b=10,bt_logit=1.2,bt_support_a=1,bt_support_b=9)
    reverse=swap_rich(data)
    assert (reverse.history_total_a==10).all()
    assert (reverse.bt_logit==-1.2).all()
    pd.testing.assert_frame_equal(swap_rich(reverse),data)


@pytest.mark.fast
def test_rich_replay_matches_core_and_ignores_own_or_future_labels():
    records=[dict(id=1,team_a=1,team_b=2,start='2026-01-01T00:00Z',end='2026-01-01T01:00Z',winner=1,status='finished',best_of=3),
             dict(id=2,team_a=1,team_b=2,start='2026-01-01T01:00Z',end='2026-01-01T02:00Z',winner=2,status='finished',best_of=3),
             dict(id=3,team_a=1,team_b=2,start='2026-01-02T00:00Z',end='2026-01-02T01:00Z',winner=1,status='finished',best_of=3)]
    rich=rich_replay(records).set_index('id')
    from scripts.workbench_forecast import replay_target
    for target in records:
        prior = [r for r in records if r['id'] != target['id']]
        pd.testing.assert_frame_equal(replay_target(prior, target), rich.loc[[target['id']]])
    core=build_features([SimpleNamespace(**r) for r in records]).set_index('id')
    pd.testing.assert_frame_equal(rich[core.columns],core)
    assert rich.loc[2,'history_total_a']==0
    changed=rich_replay([*records[:2],{**records[2],'winner':2}]).set_index('id')
    pd.testing.assert_frame_equal(rich.drop(columns='y'),changed.drop(columns='y'))


@pytest.mark.fast
def test_convex_meta_is_finite_and_respects_prior_when_columns_identical():
    x=np.full((6,3),.5)
    prior=np.array([.5,.5,0.])
    weights=convex_weights(x,np.array([0,1,0,1,0,1]),prior)
    np.testing.assert_allclose(weights,prior,atol=1e-6)
    assert np.min(weights)>=0 and weights.sum()==pytest.approx(1)


@pytest.mark.integration
@pytest.mark.parametrize('kind',['raw','rich_bt'])
def test_native_catboost_synthetic_swap_nan_cold_and_reload(kind,tmp_path):
    import joblib
    from scripts.native_baseline_models import NativeCatBoost,EXTRA
    data=pd.concat([frame()]*12,ignore_index=True)
    data['y']=np.arange(len(data))%2
    data['start']='2026-01-01T00:00Z'
    data['end']='2026-01-01T01:00Z'
    data['tier']='S'
    for p in EXTRA:
        data[p+'_a']=1.
        data[p+'_b']=2.
    data['bt_logit']=.4
    data['bt_support_a']=1.
    data['bt_support_b']=2.
    spec=dict(name='synthetic',features=kind,low_weight=.25,depth=2)
    model=NativeCatBoost(spec).fit(data,'2026-02-01T00:00Z')
    for bo in (1,3,5,np.nan):
        probe=data.assign(best_of=bo)
        np.testing.assert_allclose(model.predict(probe)+model.predict(swap_rich(probe)),1,atol=1e-12)
    path=tmp_path/'native.joblib'
    joblib.dump(model,path)
    np.testing.assert_array_equal(model.predict(data),joblib.load(path).predict(data))
    cold=data.copy()
    cold[RAW_COLUMNS]=np.nan
    cold['history_count']=0
    for p in EXTRA+['bt_support']:
        cold[p+'_a']=cold[p+'_b']=0.
    cold['bt_logit']=0.
    np.testing.assert_allclose(model.predict(cold),.5,atol=1e-12)

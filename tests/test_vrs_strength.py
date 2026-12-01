import joblib
import numpy as np
import pytest

from scripts.player_strength_data import parse_vrs
from scripts.native_baseline_models import swap_rich
from scripts.vrs_strength_models import vrs_features, VrsCatBoost, VrsScale
from test_player_strength import VRS, target
from test_player_strength_models import frame


@pytest.mark.fast
def test_vrs_features_do_not_backfill_and_leave_unknowns_missing():
    s=parse_vrs(VRS,'2026-05-04','2026-11-17T00:00Z',{'team1':{'hltv:team:1'},'team3':{'hltv:team:3'}})
    t=target()
    assert np.isnan(vrs_features(t,[s])['vrs_points_a'])
    f=vrs_features(t,[s],historical=True)
    assert f['vrs_points_a']==2000 and f['vrs_points_b']==400
    assert f['vrs_covered_a']==1 and f['vrs_age_a']==28
    reverse=vrs_features({**t,'team_a':t['team_b'],'team_b':t['team_a']},[s],historical=True)
    assert reverse['vrs_points_a']==f['vrs_points_b']
    assert np.isnan(vrs_features({**t,'start':'2026-05-06T00:00Z'},[s],historical=True)['vrs_points_a'])


def data():
    f=frame()
    for side,points,rank in [('a',1800.,5),('b',1400.,40)]:
        f['vrs_points_'+side]=points; f['vrs_rank_'+side]=rank
        f['vrs_age_'+side]=10.;f['vrs_covered_'+side]=1.
    return f.assign(vrs_schema='vrs-pre-match-strength-v1')


@pytest.mark.integration
@pytest.mark.parametrize('players',[False,True])
def test_vrs_cb_swap_schema_and_reload(players,tmp_path):
    f=data();model=VrsCatBoost(players).fit(f,'2026-02-01T00:00Z')
    for bo in (1,3,5):
        probe=f.assign(best_of=bo)
        np.testing.assert_allclose(model.predict(probe)+model.predict(swap_rich(probe)),1,atol=1e-12)
    p=tmp_path/'vrs.joblib';joblib.dump(model,p)
    np.testing.assert_array_equal(model.predict(f),joblib.load(p).predict(f))
    np.testing.assert_array_equal(model.predict(f),model.predict(f[f.columns[::-1]]))
    with pytest.raises(ValueError):model.predict(f.assign(vrs_schema='bad'))
    with pytest.raises(ValueError):model.predict(f.assign(vrs_points_a=np.inf))


@pytest.mark.integration
def test_scalar_vrs_monotonic_bo_symmetry_fallback_and_cutoff(tmp_path):
    f=data();model=VrsScale().fit(f,'2026-02-01T00:00Z')
    prior=np.full(len(f),.6)
    for bo in (1,3,5):
        probe=f.assign(best_of=bo)
        p=model.predict(probe,prior)
        np.testing.assert_allclose(p+model.predict(swap_rich(probe),1-prior),1,atol=1e-12)
    assert model.predict(f.assign(vrs_points_a=2200.),prior)[0] > model.predict(f,prior)[0] > .5
    np.testing.assert_array_equal(model.predict(f.assign(vrs_points_a=np.nan),prior),prior)
    np.testing.assert_array_equal(model.predict(f.assign(best_of=np.nan),prior),prior)
    path=tmp_path/'scale.joblib';joblib.dump(model,path)
    np.testing.assert_array_equal(model.predict(f,prior),joblib.load(path).predict(f,prior))
    with pytest.raises(ValueError):VrsScale().fit(f.assign(end='2026-02-01T00:00Z'),'2026-02-01T00:00Z')

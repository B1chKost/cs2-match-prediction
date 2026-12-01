import joblib
import numpy as np
import pytest

from scripts.series_source_profile import profile_features,ProfileCatBoost
from scripts.native_baseline_models import swap_rich
from scripts.native_baseline_models import EXTRA
from cs2_predictor.symmetric import RAW_COLUMNS
from test_bo_offset import sample


def record(key,start,available,scores,adr):
    return dict(id=key,series_id=key,source_kind='rlin_map',qc_passed=True,
        start=start,ended_at=available,available_at=available,team_a='A',team_b='B',
        round_score={'A':scores[0],'B':scores[1]},source_adr={'A':dict(value=adr,rounds=sum(scores))})


@pytest.mark.fast
def test_profile_uses_only_available_qc_maps_and_known_source_quantities():
    first=record('one','2026-05-01T00:00Z','2026-05-01T02:00Z',(13,7),100)
    second=record('two','2026-05-02T00:00Z','2026-05-02T02:00Z',(13,11),80)
    target=dict(series_id='current',team_a='A',team_b='C',start='2026-06-01T00:00Z')
    invalid={**first,'id':'invalid','qc_passed':False}
    future={**first,'id':'future','available_at':target['start']}
    own={**first,'series_id':'current'}
    x=profile_features(target,[first,second,invalid,future,own])
    assert x['source_adr_value_a']==pytest.approx((100*20+80*24)/44)
    assert x['source_score_share_a']==pytest.approx(26/44)
    assert x['source_score_maps_a']==2 and x['source_adr_rounds_a']==44
    assert np.isnan(x['source_adr_value_b']) and x['source_score_maps_b']==0
    reverse=profile_features({**target,'team_a':'C','team_b':'A'},[first,second])
    assert reverse['source_adr_value_b']==x['source_adr_value_a']


@pytest.mark.fast
def test_source_clock_offset_cannot_admit_own_match_under_another_parent():
    current=record('different-parent','2026-05-31T23:00Z','2026-05-31T23:50Z',(13,7),100)
    target=dict(series_id='current',team_a='A',team_b='B',start='2026-06-01T00:00Z')
    values=profile_features(target,[current])
    assert values['source_score_maps_a']==values['source_score_maps_b']==0


@pytest.mark.integration
def test_profile_model_schema_nan_inf_swap_cold_and_reload(tmp_path):
    frame=sample()
    missing=profile_features(dict(series_id='target',team_a='A',team_b='B',start='2026-06-01T00:00Z'),[])
    for k,v in missing.items():frame[k]=v
    frame['source_profile_schema']='series-source-profile-v1'
    model=ProfileCatBoost().fit(frame,'2026-02-01T00:00Z')
    for bo in (1,3,5):
        probe=frame.assign(best_of=bo)
        np.testing.assert_allclose(model.predict(probe)+model.predict(swap_rich(probe)),1,atol=1e-12)
    path=tmp_path/'profile.joblib';joblib.dump(model,path)
    np.testing.assert_array_equal(model.predict(frame),joblib.load(path).predict(frame))
    np.testing.assert_array_equal(model.predict(frame),model.predict(frame[frame.columns[::-1]]))
    cold=frame.copy();cold[RAW_COLUMNS]=np.nan;cold['history_count']=0
    for k in EXTRA:cold[k+'_a']=cold[k+'_b']=0
    np.testing.assert_allclose(model.predict(cold),.5,atol=1e-12)
    with pytest.raises(ValueError):model.predict(frame.assign(source_adr_value_a=np.inf))
    with pytest.raises(ValueError):model.predict(frame.assign(source_profile_schema='old-map-schema'))

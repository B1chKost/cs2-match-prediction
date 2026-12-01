from copy import deepcopy
import math

import numpy as np
import pytest

from scripts.map_native_models import NativeMapCatBoost, MapTeamModel, partial_map_features, swap_maps


def target():
    return dict(id='target-m1',series_id='target',start='2026-06-02T00:00Z',
                team_a='A',team_b='B',map_name='de_nuke',team_a_win=1,
                ended_at='2026-06-02T02:00Z',available_at='2026-06-02T02:00Z',
                schema='premap-native-missing-v1',qc_passed=True,features={'elo_diff':0.,'adr_diff':None})


def history():
    return [{**target(),'id':'past-m1','series_id':'past','start':'2026-06-01T00:00Z',
        'ended_at':'2026-06-01T02:00Z','available_at':'2026-06-01T02:00Z','source_kind':'rlin_map',
        'aggregate_groups':{'ct_win':True,'adr':False},
        'aggregates':{'A':{'ct_win':{'value':.7,'n':10},'adr':{'value':99.,'n':100}},
                      'B':{'ct_win':{'value':.5,'n':10}}}}]


@pytest.mark.fast
def test_partial_valid_group_survives_missing_combat_and_retains_one_side():
    f=partial_map_features(target(),history())
    assert f['ct_win_value_a']==.7 and f['ct_win_n_a']==10
    assert f['ct_win_value_b']==.5
    assert math.isnan(f['adr_value_a']) and f['adr_n_a']==0
    rows=history();del rows[0]['aggregates']['B']['ct_win']
    f=partial_map_features(target(),rows)
    assert f['ct_win_value_a']==.7 and math.isnan(f['ct_win_value_b'])


@pytest.mark.fast
def test_partial_features_exclude_entire_own_series_and_late_availability():
    old=history();own={**old[0],'id':'own-m1','series_id':'target'}
    late={**old[0],'id':'late-m1','available_at':target()['start']}
    f=partial_map_features(target(),[*old,own,late])
    assert f['ct_win_n_a']==10 and f['ct_win_coverage_a']==1
    empty=partial_map_features(target(),[own,late])
    assert math.isnan(empty['ct_win_value_a']) and empty['ct_win_n_a']==0


@pytest.mark.fast
def test_numeric_native_nan_is_distinct_from_zero_and_inf_refused():
    model=NativeMapCatBoost();model.maps_=['de_nuke']
    a=target();b=deepcopy(a);b['features']['adr_diff']=0.
    x=model.matrix([a,b])
    assert np.isnan(x.to_numpy(float)[0]).any()
    assert not np.array_equal(x.to_numpy(float)[0],x.to_numpy(float)[1],equal_nan=True)
    bad=deepcopy(a);bad['features']['elo_diff']=np.inf
    with pytest.raises(ValueError,match='Infinite'):
        model.matrix([bad])


@pytest.mark.fast
def test_map_swap_exchanges_side_context_and_complements_map_label():
    a=target();a['features'].update(partial_map_features(a,history()))
    b=swap_maps([a])[0]
    assert b['team_a']=='B' and b['team_a_win']==0 and b['map_name']==a['map_name']
    assert b['features']['ct_win_value_a']==.5
    c=swap_maps([b])[0]
    assert c['team_a_win']==a['team_a_win'] and c['team_a']==a['team_a']
    for k,v in a['features'].items():
        assert (v is None and c['features'][k] is None) or (isinstance(v,float) and math.isnan(v) and math.isnan(c['features'][k])) or v==c['features'][k]


@pytest.mark.integration
@pytest.mark.parametrize('kind',['signed','context','map_BT'])
def test_map_models_fit_map_labels_native_missing_swap_reload_and_bo_independence(kind,tmp_path):
    import joblib
    rows=[]
    for i in range(24):
        r=target();r['id']=str(i);r['series_id']=str(i//2)
        r['team_a_win']=int(i%4<2);r['features']['elo_diff']=100. if r['team_a_win'] else -100.
        r['map_name']='de_nuke' if i%2 else 'de_ancient'
        rows.append(r)
    model=MapTeamModel(.5) if kind=='map_BT' else NativeMapCatBoost(kind)
    model.fit(rows,'2026-06-03T00:00Z')
    assert model.target_unit_=='map'
    p=model.predict(rows)
    np.testing.assert_allclose(p+model.predict(swap_maps(rows)),1,atol=1e-12)
    path=tmp_path/'map.joblib';joblib.dump(model,path)
    np.testing.assert_array_equal(p,joblib.load(path).predict(rows))
    for bo in (1,3,5):
        np.testing.assert_array_equal(p,model.predict([{**r,'best_of':bo} for r in rows]))
    cold=target();cold['team_a']='newA';cold['team_b']='newB';cold['features']={'elo_diff':0.}
    np.testing.assert_allclose(model.predict([cold]),.5,atol=1e-12)
    with pytest.raises(ValueError,match='cutoff'):
        model.fit(rows,'2026-06-02T01:00Z')

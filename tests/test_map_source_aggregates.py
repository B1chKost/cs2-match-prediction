from copy import deepcopy
import math

import pytest

from scripts.map_source_aggregates import source_adr_observation,source_adr_features,SourceMapCatBoost


def record():
    return dict(id='map1',series_id='s1',qc_passed=True,source_kind='rlin_map',
        team_a='hltv:team:1',team_b='hltv:team:2',team_a_name='A',team_b_name='B',
        start='2026-01-01T00:00Z',ended_at='2026-01-01T02:00Z',available_at='2026-01-01T02:00Z',
        round_score={'hltv:team:1':13,'hltv:team:2':10})


def native():
    return dict(id='map1',teamStats=[dict(teamName='B',adr=70.),dict(teamName='A',adr=85.)],
        metadata={'metadata':{'teams':[dict(name='A',hltvTeamId=1),dict(name='B',hltvTeamId=2)]}})


@pytest.mark.fast
def test_source_aggregate_binds_identity_not_display_order_without_full_event_qc():
    r=record();m=native()
    q=source_adr_observation(r,m)
    assert q['hltv:team:1']=={'value':85.,'rounds':23}
    assert q['hltv:team:2']=={'value':70.,'rounds':23}
    m['teamStats'].reverse()
    assert source_adr_observation(r,m)==q


@pytest.mark.fast
def test_bad_source_metric_becomes_missing_only_for_affected_team():
    m=native();m['teamStats'][0]['adr']=float('inf')
    q=source_adr_observation(record(),m)
    assert 'hltv:team:2' not in q and q['hltv:team:1']['value']==85.
    m=native();m['metadata']['metadata']['teams'][1]['hltvTeamId']=3
    assert 'hltv:team:2' not in source_adr_observation(record(),m)
    with pytest.raises(ValueError,match='label'):
        source_adr_observation({**record(),'qc_passed':False},native())


@pytest.mark.fast
def test_source_history_keeps_missing_and_excludes_future_and_own_series():
    r=record();r['source_adr']=source_adr_observation(r,native())
    target={**record(),'id':'target','series_id':'target','start':'2026-01-02T00:00Z'}
    own={**r,'series_id':'target'};future={**r,'available_at':target['start']}
    f=source_adr_features(target,[r,own,future])
    assert f['source_adr_value_a']==85. and f['source_adr_rounds_a']==23
    assert f['source_adr_maps_a']==1
    empty=source_adr_features(target,[own,future])
    assert math.isnan(empty['source_adr_value_a']) and empty['source_adr_rounds_a']==0


@pytest.mark.fast
def test_source_and_event_adr_have_separate_columns_and_native_missing():
    import numpy as np
    from scripts.map_native_models import swap_maps
    r={**record(),'map_name':'de_nuke','features':{'elo_diff':0.,'adr_value_a':90.,'source_adr_value_a':85.}}
    model=SourceMapCatBoost();model.maps_=['de_nuke']
    x=model.matrix([r])
    assert x.adr_value_a.iloc[0]==90. and x.source_adr_value_a.iloc[0]==85.
    assert math.isnan(x.source_adr_value_b.iloc[0])
    reverse=model.matrix(swap_maps([r]))
    assert reverse.source_adr_value_b.iloc[0]==85.
    bad=deepcopy(r);bad['features']['source_adr_value_a']=np.inf
    with pytest.raises(ValueError,match='Infinite'):
        model.matrix([bad])


@pytest.mark.integration
def test_source_native_model_reload_preserves_missing_and_map_target(tmp_path):
    import joblib
    import numpy as np
    from scripts.map_native_models import swap_maps
    rows=[]
    for i in range(16):
        r={**record(),'id':str(i),'series_id':str(i),'map_name':'de_nuke','schema':'premap-source-adr-v1',
           'team_a_win':i%2,'features':{'elo_diff':0.,'source_adr_value_a':80.+i,'source_adr_value_b':70.}}
        rows.append(r)
    model=SourceMapCatBoost().fit(rows,'2026-01-02T00:00Z')
    p=model.predict(rows)
    np.testing.assert_allclose(p+model.predict(swap_maps(rows)),1,atol=1e-12)
    path=tmp_path/'source.joblib';joblib.dump(model,path)
    np.testing.assert_array_equal(p,joblib.load(path).predict(rows))
    assert model.target_unit_=='map'

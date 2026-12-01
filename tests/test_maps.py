from copy import deepcopy

import pytest

from cs2_predictor.maps import (join_series, event_key, make_dataset, history_features,
                                temporal_split, MapBaseline, series_probability)

pytestmark = pytest.mark.fast


def series(key='r', **kw):
    return dict(id=key, teams=['Vitality', 'MOUZ'], event='IEM Cologne Major 2026',
                stage='Stage 1', start='2026-06-01T10:00:00Z', **kw)


def test_join_swap_aliases_utc_and_ambiguity():
    a, b = series(), series('p')
    b.update(teams=[' mouz ', 'VITALITY'], start='2026-06-01T13:00:00+03:00')
    assert join_series([a], [b])[0]['pandascore_id'] == 'p'
    assert join_series([a], [b, {**b, 'id': 'p2'}])[0]['status'] == 'ambiguous'
    b['stage'] = 'Stage 2'
    assert join_series([a], [b])[0]['status'] == 'unmatched'
    assert event_key('ESL Pro League Season 24') == event_key('ESL Pro League Season 24 2026')


def test_join_is_one_to_one_and_preserves_academy():
    a,b=series(),series('p')
    assert all(r['status']=='ambiguous' for r in join_series([a,{**a,'id':'r2'}],[b]))
    b['teams']=['Vitality Academy','MOUZ']
    assert join_series([a],[b])[0]['status']=='unmatched'


def test_generic_group_stage_is_not_numbered_stage():
    a,b=series(),series('p')
    a.update(event='ESL Pro League Season 24',stage='Upper bracket quarter-final')
    b.update(event='ESL Pro League Season 24 2026',stage='Group Stage')
    assert join_series([a],[b])[0]['status']=='matched'


def history():
    return [dict(id='old-map',series_id='old-series',team_a='A',team_b='B',map_name='de_nuke',
                 start='2026-01-01T10:00:00Z',ended_at='2026-01-01T11:00:00Z',
                 available_at='2026-01-01T12:00:00Z',team_a_win=1)]


def target():
    return dict(id='new-map',series_id='new-series',team_a='A',team_b='B',map_name='de_nuke',
                start='2026-02-01T10:00:00Z',team_a_win=0)


def test_features_block_future_publication_and_same_series():
    t=target();h=history();good=history_features(t,h)
    assert good['history_a']==1 and good['map_wr_diff']>0
    h[0]['available_at']='2026-03-01T00:00:00Z'
    assert history_features(t,h)['history_a']==0
    h=history();h[0]['series_id']=t['series_id']
    assert history_features(t,h)['history_a']==0
    h=history();h[0]['ended_at']=t['start']
    assert history_features(t,h)['history_a']==0


def test_dataset_unique_ids_split_and_no_label_features():
    records=[{**target(), 'id':str(i),'series_id':str(i//2),
              'start':f'2026-02-{i//2+1:02}T10:00:00Z'} for i in range(20)]
    rows=make_dataset(records,history())
    splits=temporal_split(rows)
    groups=[{r['series_id'] for r in s} for s in splits.values()]
    assert all(not a&b for i,a in enumerate(groups) for b in groups[i+1:])
    changed=deepcopy(records);changed[0]['team_a_win']=1
    assert make_dataset(changed,history())[0]['features']==rows[0]['features']
    with pytest.raises(ValueError,match='Duplicate'):
        make_dataset(records+[records[0]],history())


def test_baseline_swap_pool_and_missing_history():
    model=MapBaseline();t=target();f=history_features(t,history())
    p=model.predict(f)
    t.update(team_a='B',team_b='A')
    assert model.predict(history_features(t,history()))==pytest.approx(1-p)
    assert model.predict(history_features(t,[]))==.5
    t['map_name']='de_mirage'
    assert 0<model.predict(history_features(t,history()))<1


@pytest.mark.parametrize('n',[1,3,5])
def test_veto_series_probability(n):
    ps=[.6]*n
    assert series_probability(ps)+series_probability([1-p for p in ps])==pytest.approx(1)
    assert series_probability([.5]*n)==pytest.approx(.5)
    with pytest.raises(ValueError):
        series_probability([.5,.5])


def test_raw_target_orientation_and_event_parentage():
    from cs2_predictor.map_data import map_record
    s=dict(id='1',team1='MOUZ',team2='NRG',matchTime=1760000000,bestOf=3)
    m=dict(id='hltv-1-m2',series_id='1',mapName='de_nuke',mapNumber=2,
           winner='NRG',downloaded_at='2026-01-01T00:00:00Z',parsed_at='2026-01-01T01:00:00Z',
           metadata={'metadata':{'playerTeams':[dict(teamName='MOUZ',teamHltvTeamId='1'),dict(teamName='NRG',teamHltvTeamId='2')]}})
    qc=dict(event_qc_passed=True,lossless_roundtrip=True,raw_sha256='hash',source_score={'hltv:team:2':13,'hltv:team:1':5},rounds=18,parsed_path='parsed/map2')
    row=map_record(s,m,qc,dict(sha256='hash',path='raw/cas'))
    assert row['team_a_win']==0 and row['series_id']=='rlin:1'
    assert row['events']['map_id']==m['id'] and row['events']['parsed_path']=='parsed/map2'
    m['winner']='MOUZ'
    with pytest.raises(ValueError,match='winner'):
        map_record(s,m,qc,dict(sha256='hash',path='raw/cas'))


def test_training_labels_must_be_available_at_fit_cutoff():
    from cs2_predictor.map_training import available_training_rows
    rows=[dict(available_at='2026-03-01T00:00:00Z'),dict(available_at='2026-01-01T00:00:00Z')]
    assert available_training_rows(rows,'2026-02-01T00:00:00Z')==rows[1:]


def test_research_availability_is_explicit_and_separate():
    from cs2_predictor.map_data import apply_availability
    row={**history()[0], 'available_at':'2026-11-01T00:00:00Z','ended_at':'2026-11-01T00:00:00Z'}
    strict=apply_availability(row,'strict','2026-01-01T11:00:00Z')
    research=apply_availability(row,'historical-backtest','2026-01-01T11:00:00Z')
    assert row['available_at']=='2026-11-01T00:00:00Z'
    assert strict['available_at']==row['available_at']
    assert history_features(target(),[strict])['history_a']==0
    assert history_features(target(),[research])['history_a']==1
    assert research['observed_available_at']==row['available_at']
    assert research['availability_assumption']=='available_after_series_end'
    unknown=apply_availability(row,'historical-backtest',None)
    assert unknown['available_at'] is None
    with pytest.raises(ValueError):
        apply_availability(row,'invented','2026-01-01T11:00:00Z')


def test_research_schema_and_same_series_exclusion():
    from cs2_predictor.map_data import apply_availability
    h=apply_availability(history()[0],'historical-backtest','2026-01-01T11:00:00Z')
    rows=make_dataset([target()],[h],availability_mode='historical-backtest')
    assert rows[0]['schema']=='premap-v1-historical-backtest'
    h['series_id']=target()['series_id']
    assert make_dataset([target()],[h],availability_mode='historical-backtest')[0]['features']['history_a']==0
    with pytest.raises(ValueError,match='mix'):
        make_dataset([target()],[h])


def test_small_research_fit_policy_does_not_enable_strict_or_catboost():
    from cs2_predictor.map_training import fit_kinds
    rows=[dict(team_a_win=i%2,features={'history_a':1,'history_b':0}) for i in range(89)]
    assert fit_kinds(rows,21,'historical-backtest')==['logistic']
    assert fit_kinds(rows,21,'strict')==[]
    assert fit_kinds(rows[:20],21,'historical-backtest')==[]

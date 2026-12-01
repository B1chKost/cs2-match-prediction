import pytest

from scripts.early_history_contrast import normalize_early, qualify_rlin
from scripts.baseline_research_models import temporal_split
from scripts.native_baseline_models import rich_replay

pytestmark = pytest.mark.fast


def row():
    return dict(id=1,source_key='pandascore:100',team_a=1,team_b=2,winner=2,
                a_key='pandascore:10',b_key='pandascore:20',winner_key='pandascore:20',
                a_name='Alpha',b_name='Beta',tier='S',best_of=3,status='finished',
                start='2026-01-02T00:00Z',end='2026-01-02T02:00Z')


def test_external_ids_override_staging_ids_and_new_ids_are_stable():
    r=row()
    a=normalize_early([r],{'pandascore:10':91},[])
    b=normalize_early([{**r,'id':999,'team_a':81,'team_b':82,'winner':82}],{'pandascore:10':91},[])
    assert a['rows']==b['rows']
    n=a['rows'][0]
    assert n['team_a']==91 and n['team_b']<0 and n['winner']==n['team_b']
    assert n['id']<0 and n['source_key']==r['source_key']


def test_invalid_results_are_excluded_and_duplicate_source_ids_refused():
    r=row()
    report=normalize_early([r,{**r,'source_key':'pandascore:101','end':None}],{},[])
    assert len(report['rows'])==1 and len(report['rejected'])==1
    with pytest.raises(ValueError,match='duplicate'):
        normalize_early([r,r],{},[])
    with pytest.raises(ValueError,match='overlap'):
        normalize_early([r],{},[{'source_key':r['source_key']}])


def test_real_completion_controls_features_and_fit_boundary():
    records=normalize_early([row()],{},[])['rows']
    target={**records[0],'id':50,'source_key':'pandascore:200','start':'2026-01-02T01:00Z','end':'2026-01-02T03:00Z'}
    frame=rich_replay([*records,target])
    assert frame.set_index('id').loc[50,'history_total_a']==0
    train,_=temporal_split(frame,'2026-01-02T02:00Z','2026-01-03T00:00Z')
    assert train.empty


def catalog():
    return [{'series':[dict(id='500',team1='Alpha',team2='Beta',winner='Beta',bestOf=3,
        score1=0,score2=2,matchTime=1767312000,
        maps=[dict(winner='Beta'),dict(winner='Beta')])]}]


def test_rlin_join_needs_unique_time_bo_and_named_result_consensus():
    records=normalize_early([row()],{},[])['rows']
    report=qualify_rlin(catalog(),records)
    assert len(report['rows'])==1 and report['rows'][0]['source_key']=='pandascore:100'
    assert report['links'][0]['rlin_id']=='500'
    bad=catalog();bad[0]['series'][0]['maps'][0]['winner']='Alpha'
    assert qualify_rlin(bad,records)['rejected'][0]['reason']=='series_map_named_winner_conflict'
    duplicate=[*records,{**records[0],'id':-999,'source_key':'pandascore:101'}]
    assert qualify_rlin(catalog(),duplicate)['rejected'][0]['reason']=='ambiguous_or_missing_match'

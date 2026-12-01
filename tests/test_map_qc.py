from copy import deepcopy

import pytest

from cs2_predictor.map_qc import assess_map, research_availability

pytestmark=pytest.mark.fast


def fixture():
    series=dict(id='1',team1='A',team2='B',matchTime=1760000000,bestOf=3)
    players=[dict(steamid=str(76500000000000000+i),teamName='A' if i<5 else 'B',teamHltvTeamId='1' if i<5 else '2') for i in range(10)]
    md=dict(teams=[dict(name='A',hltvTeamId='1'),dict(name='B',hltvTeamId='2')],playerTeams=players)
    m=dict(id='hltv-1-m1',series_id='1',mapName='de_nuke',mapNumber=1,winner='A',score='13-0',
           teamStats=[dict(teamName='A',won=True),dict(teamName='B',won=False)],metadata={'metadata':md})
    rounds=[dict(round_number=i+1,winner_team_num=2 if i<12 else 3,start_tick=i*100,end_tick=(i+1)*100,
                 ct_equip_value=1000,t_equip_value=1000,
                 start_players=[dict(steamid=p['steamid'],side=('T' if j<5 else 'CT') if i<12 else ('CT' if j<5 else 'T')) for j,p in enumerate(players)]) for i in range(13)]
    payload=dict(map='de_nuke',matchorder=1,final_score='0-13',rounds=rounds,match_stats={})
    return series,m,payload


def test_ticks_not_required_for_map_label_and_levels_independent():
    s,m,p=fixture()
    q=assess_map(s,m,p,{'event_qc_passed':False,'qc_errors':['ticks']})
    assert q['map_result']['passed'] and q['round_stats']['passed']
    assert not q['full_event']['passed']
    assert q['map_result']['winner']=='hltv:team:1'


def test_known_winner_conflict_is_never_accepted():
    s,m,p=fixture();m['winner']='B'
    assert 'named_winner_conflict' in assess_map(s,m,p,{})['map_result']['reasons']
    m['teamStats'][0]['won']=False;m['teamStats'][1]['won']=True
    assert 'raw_winner_conflict' in assess_map(s,m,p,{})['map_result']['reasons']


def test_result_metadata_can_survive_unusable_round_events():
    s,m,p=fixture();p['rounds'][0]['winner_team_num']=None
    q=assess_map(s,m,p,{})
    assert q['map_result']['passed'] and not q['round_stats']['passed']
    assert q['map_result']['evidence_type']=='named_result_consensus'


def test_resolved_raw_winner_does_not_require_loser_stat_name():
    s,m,p=fixture();m['teamStats'][1]['teamName']='Unknown'
    q=assess_map(s,m,p,{})
    assert q['map_result']['passed'] and q['map_result']['evidence_type']=='raw_rounds_and_named_result'


def test_score_orientation_swap_and_missing_player_external_id():
    s,m,p=fixture();m['score']='0-13'
    for player in m['metadata']['metadata']['playerTeams']:player['teamHltvTeamId']=None
    s['team1'],s['team2']='B','A'
    q=assess_map(s,m,p,{})
    assert q['map_result']['passed'] and q['map_result']['winner']=='hltv:team:1'


def test_reject_bad_teams_map_date_and_terminal_score():
    for field,value,reason in [('mapName','de_mirage','map_name_conflict'),('score','12-12','invalid_result_score')]:
        s,m,p=fixture();m[field]=value
        assert reason in assess_map(s,m,p,{})['map_result']['reasons']
    s,m,p=fixture();m['metadata']['metadata']['teams'][1]['hltvTeamId']='1'
    assert not assess_map(s,m,p,{})['map_result']['passed']


def test_research_completion_no_pandascore_dependency():
    row=dict(start='2026-01-01T10:00:00Z',series_id='s',available_at='2026-11-01T00:00:00Z')
    r=research_availability(row,{},None)
    assert r['available_at']=='2026-01-03T10:00:00+00:00'
    assert r['availability_assumption']=='series_completed_within_48h'
    assert r['observed_available_at']==row['available_at']
    p={'match_stats':{'created_at':'2026-01-02T10:00:00Z'}}
    r=research_availability(row,p,None)
    assert r['availability_source']=='raw.match_stats.created_at'
    assert r['available_at']=='2026-01-02T10:00:00+00:00'


def test_partial_raw_result_cannot_contradict_named_winner():
    s,m,p=fixture();m['winner']='B';m['teamStats'][0]['won']=False;m['teamStats'][1]['won']=True
    p['rounds'].append({'round_number':14,'winner_team_num':None})
    assert 'raw_winner_conflict' in assess_map(s,m,p,{})['map_result']['reasons']


def test_combined_features_use_panda_and_lagged_event_history():
    from cs2_predictor.maps import combined_features
    target=dict(series_id='new',start='2026-02-01T00:00:00Z',team_a='A',team_b='B',map_name='de_nuke',best_of=3)
    h=dict(id='old',series_id='old',team_a='A',team_b='B',team_a_win=1,map_name='de_nuke',
           start='2026-01-01T00:00:00Z',ended_at='2026-01-02T00:00:00Z',available_at='2026-01-02T00:00:00Z',
           source_kind='rlin_map',aggregates={'A':{'round_share':{'value':.7,'n':20}},'B':{'round_share':{'value':.3,'n':20}}})
    f=combined_features(target,[h])
    assert f['round_share_diff']==pytest.approx(.4) and f['panda_history_a']==0
    h['series_id']='new'
    assert combined_features(target,[h])['round_share_diff'] is None


def test_existing_player_metrics_aggregate_by_historical_membership():
    from cs2_predictor.map_qc import player_aggregates
    metrics={'players':{'s1':{'adr':{'value':80.,'n':20},'trade':{'value':.2,'n':5}},'s2':{'adr':{'value':60.,'n':20}}}}
    bindings=[dict(steamid='s1',teamHltvTeamId='1'),dict(steamid='s2',teamHltvTeamId='1')]
    out=player_aggregates(metrics,bindings)
    assert out['hltv:team:1']['adr']=={'value':70.,'n':40}
    assert out['hltv:team:1']['trade']['n']==5


def test_panda_history_keeps_unmapped_opponents_without_name_merging():
    from cs2_predictor.map_data import history_team_ids
    mapping={'pandascore:1':{'canonical':'hltv:team:10','conflict':False}}
    assert history_team_ids(['pandascore:1','pandascore:999'],mapping)==['hltv:team:10','pandascore:999']
    mapping['pandascore:999']={'canonical':None,'conflict':True}
    assert history_team_ids(['pandascore:1','pandascore:999'],mapping) is None

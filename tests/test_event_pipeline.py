"""Independent small MR12 fixture; no local database or parser required."""
from copy import deepcopy

import pytest

from demo_ingestion.event_features import match_candidates, quality_control, aggregate_history, map_features

pytestmark = pytest.mark.fast


@pytest.fixture
def card():
    teams = {'ps:1': [str(76561198000000000+i) for i in range(5)],
             'ps:2': [str(76561198000000010+i) for i in range(5)]}
    rounds = []
    for n in range(1, 14):
        ct, t = ('ps:1', 'ps:2') if n <= 12 else ('ps:2', 'ps:1')
        rounds.append(dict(round_num=n, start_tick=n*100, freeze_end_tick=n*100+10,
                           end_tick=n*100+90, ct=ct, t=t, winner='ps:1',
                           equipment={ct:25000, t:5000},
                           participants=teams, pistol=n in (1,13)))
    return dict(match_id='pandascore:100', map_id='pandascore:game:1', source_id='fixture',
                demo_hash='a'*64, parser_version='fixture-v1', map_name='de_nuke', patch='test-build',
                map_number=1, tournament_id='ps:event:1', teams=teams, score={'ps:1':13,'ps:2':0},
                winner='ps:1', start='2026-06-01T10:00:00Z', end='2026-06-01T11:00:00Z',
                available_at='2026-06-01T12:00:00Z', technical_status='success', download_verified=True,
                authority={'reference':'fixture://review/1','reviewer':'test','trusted':True},
                mapping_verified=True, rounds=rounds, kills=[], damages=[],
                completeness={'kills':True,'damages':False,'economy':True})


def test_strict_matching_and_ambiguity(card):
    candidate = deepcopy(card)
    assert match_candidates(card,[candidate])['status']=='verified'
    assert match_candidates(card,[candidate,deepcopy(candidate)])['status']=='needs_review'
    candidate['score']['ps:2']=1
    assert match_candidates(card,[candidate])['status']=='needs_review'
    candidate=deepcopy(card); candidate['authority']['trusted']=False
    assert match_candidates(card,[candidate])['status']=='needs_review'
    candidate=deepcopy(card); candidate['teams']['ps:1'][0]='nickname'
    assert match_candidates(card,[candidate])['status']=='needs_review'


def test_qc_and_economy(card):
    q=quality_control(card)
    assert q['qc_passed'] and q['groups']['economy'] and not q['groups']['damage']
    f=map_features(card)['teams']['ps:1']
    # Rounds 1 and 13 are pistols, leaving eleven non-pistol buys.
    assert f['anti_eco']['successes']==11 and f['anti_eco']['n']==11
    assert f['full_buy']['value']==pytest.approx(12/13)
    assert f['ct_win']['n']==12 and f['t_win']['n']==1
    # Conditional opportunities are not missing rounds.
    assert f['t_win']['missing_fraction']==0


@pytest.mark.parametrize('mutation,reason',[
    (lambda c:c['rounds'].pop(),'score'),
    (lambda c:c['rounds'].append(deepcopy(c['rounds'][0])),'round_sequence'),
    (lambda c:c['teams']['ps:1'].__setitem__(0,None),'steamids'),
    (lambda c:c['rounds'][0].__setitem__('t','ps:1'),'sides'),
    (lambda c:c['rounds'][0].__setitem__('end_tick',0),'ticks'),
    (lambda c:c.__setitem__('mapping_verified',False),'mapping'),
    (lambda c:c['completeness'].__setitem__('kills',False),'kills_incomplete'),
])
def test_fail_closed(card,mutation,reason):
    mutation(card)
    assert reason in quality_control(card)['errors']
    with pytest.raises(ValueError): map_features(card)


def test_empty_economy_is_missing(card):
    card['rounds'][0]['equipment']={}
    assert not quality_control(card)['groups']['economy']
    assert map_features(card)['teams']['ps:1']['full_buy']['value'] is None


def test_history_temporal_dedup_swap_and_unknown_roster(card):
    opts=dict(prediction_time='2026-07-01T00:00:00Z',target_match_id='pandascore:200')
    f=aggregate_history([card,deepcopy(card)],['ps:1','ps:2'],**opts)
    assert f['teams']['ps:1']['map_win']['n']==1
    assert f==aggregate_history([card],['ps:2','ps:1'],**opts)
    assert f['roster'] is None
    assert f['teams']['ps:1']['map_win']['value']==pytest.approx(2/3)
    assert aggregate_history([card],['ps:1'],**{**opts,'target_match_id':card['match_id']})['teams']['ps:1']['map_win']['value'] is None
    card['available_at']=None
    assert aggregate_history([card],['ps:1'],**opts)['teams']['ps:1']['map_win']['n']==0
    assert aggregate_history([card],['ps:1'],strict_availability=False,**opts)['availability_verified'] is False


def test_future_boundary_patch_insufficient_history(card):
    for field in ('end','available_at'):
        changed=deepcopy(card); changed[field]='2026-07-01T00:00:00Z'
        f=aggregate_history([changed],['ps:1'],prediction_time=changed[field],target_match_id='other')
        assert f['teams']['ps:1']['map_win']['value'] is None
    f=aggregate_history([card],['ps:1'],prediction_time='2026-12-01T00:00:00Z',target_match_id='other')
    assert f['teams']['ps:1']['map_win']['value'] is None


def test_overtime(card):
    # MR12 + MR3 overtime: 16:12, side switches every three OT rounds.
    original=deepcopy(card['rounds'][0]); card['rounds']=[]
    for n in range(1,29):
        r=deepcopy(original); r.update(round_num=n,start_tick=n*100,freeze_end_tick=n*100+10,end_tick=n*100+90)
        ct='ps:1' if (n<=12 or 25<=n<=27) else 'ps:2'
        r.update(ct=ct,t='ps:2' if ct=='ps:1' else 'ps:1',winner='ps:1' if n<=12 or n>=25 else 'ps:2')
        card['rounds'].append(r)
    card['score']={'ps:1':16,'ps:2':12}
    assert quality_control(card)['qc_passed']


def test_duplicate_events(card):
    k=dict(round_num=1,tick=120,attacker=card['teams']['ps:1'][0],victim=card['teams']['ps:2'][0])
    card['kills']=[k,dict(k)]
    assert 'duplicate_kills' in quality_control(card)['errors']


def test_untrusted_mapping_and_early_terminal(card):
    c=deepcopy(card); c['authority']={}
    assert not quality_control(c)['qc_passed']
    # An extra round after a completed 13:0 is a restart/concatenation defect.
    c=deepcopy(card); extra=deepcopy(c['rounds'][-1]); extra.update(round_num=14,start_tick=1400,freeze_end_tick=1410,end_tick=1490,winner='ps:2')
    c['rounds'].append(extra); c['score']['ps:2']=1
    assert 'early_terminal' in quality_control(c)['errors']


def test_player_history_requires_dated_roster_and_minimum_maps(card):
    opts=dict(prediction_time='2026-07-01T00:00:00Z',target_match_id='other')
    roster=dict(known_at='2026-06-30T00:00:00Z',teams=card['teams'],source='fixture://roster')
    f=aggregate_history([card],list(card['teams']),roster=roster,**opts)
    p=card['teams']['ps:1'][0]
    assert f['players'][p]['last5']['adr']['value'] is None
    assert f['players'][p]['last5']['maps']==1
    roster['known_at']=opts['prediction_time']
    with pytest.raises(ValueError,match='Future roster'): aggregate_history([card],list(card['teams']),roster=roster,**opts)


def test_map_patch_partition_and_five_map_form(card):
    cards=[]
    for i in range(5):
        c=deepcopy(card); c['map_id']='pandascore:game:'+str(i); c['match_id']='pandascore:'+str(i)
        c['completeness']['damages']=True
        cards.append(c)
    newer=deepcopy(cards[-1]); newer.update(map_id='pandascore:game:99',patch='new-build'); cards.append(newer)
    roster=dict(known_at='2026-06-30T00:00:00Z',teams=card['teams'],source='fixture://roster')
    f=aggregate_history(cards,list(card['teams']),prediction_time='2026-07-01T00:00:00Z',target_match_id='other',roster=roster)
    assert f['map_patch_features']['de_nuke@test-build']['ps:1']['map_win']['n']==5
    assert f['map_patch_features']['de_nuke@new-build']['ps:1']['map_win']['n']==1
    p=card['teams']['ps:1'][0]
    assert f['players'][p]['last5']['adr']['value']==0
    assert f['roster_summary']['ps:1']['adr_last5']['coverage']==1


def test_player_damage_opening_and_pairs(card):
    a,b=card['teams']['ps:1'][:2]; enemy=card['teams']['ps:2'][0]
    card['kills']=[dict(round_num=1,tick=120,attacker=enemy,victim=b),
                   dict(round_num=1,tick=125,attacker=a,victim=enemy)]
    card['damages']=[dict(round_num=1,tick=125,attacker=a,victim=enemy,damage=80,utility=False)]
    card['completeness']['damages']=True; card['tick_rate']=64
    f=map_features(card)
    assert f['players'][a]['adr']['value']==pytest.approx(80/13)
    assert f['pairs'][a+'>'+b]['trade']['successes']==1
    assert f['pairs'][a+'>'+b]['trade']['n']==1
    assert f['players'][enemy]['opening']['successes']==1


def test_parquet_adapter_checksums_and_idempotence(card,tmp_path):
    import hashlib,json
    import pandas as pd
    from demo_ingestion.event_pipeline import read_tables, canonical_map, write_result
    native_rounds=[]; freeze=[]; economy=[]
    for r in card['rounds']:
        native_rounds.append({k:r[k] for k in ('round_num','start_tick','freeze_end_tick','end_tick')} | {'winner_side':'counter-terrorist' if r['winner']==r['ct'] else 'terrorist'})
        for side in ('ct','t'):
            for p in card['teams'][r[side]]:
                freeze.append(dict(round_num=r['round_num'],steamid=p,side='counter-terrorist' if side=='ct' else 'terrorist'))
            economy.append(dict(round_num=r['round_num'],side='counter-terrorist' if side=='ct' else 'terrorist',equipment_value=r['equipment'][r[side]],n_players=5))
    # Real demo #1261 has a post-map suicide with null round_num. A mixed
    # nullable integer column must preserve null, not turn it into float NaN.
    player=card['teams']['ps:1'][0]; enemy=card['teams']['ps:2'][0]
    frames={'rounds':native_rounds,'freeze_states':freeze,'round_economy':economy,
            'kills':[dict(round_num=1,tick=120,attacker_steamid=player,victim_steamid=enemy),
                     dict(round_num=None,tick=70376,attacker_steamid=player,victim_steamid=player)]}
    manifest={'status':'success','input_sha256':card['demo_hash'],'parser_version':'fixture-v1','tables':{},'played_at':card['start']}
    for name,rows in frames.items():
        p=tmp_path/(name+'.parquet'); pd.DataFrame(rows).to_parquet(p,index=False)
        manifest['tables'][name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    tables,m=read_tables(tmp_path)
    assert tables['kills'][1]['round_num'] is None
    converted=canonical_map(tables,m,card)
    assert len(converted['kills'])==1
    assert quality_control(converted)['qc_passed']
    output=tmp_path/'result.json'; write_result(output,map_features(converted)); first=output.read_bytes()
    write_result(output,map_features(converted)); assert first==output.read_bytes()
    (tmp_path/'rounds.parquet').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='checksum'): read_tables(tmp_path)

import gzip
import hashlib
import json
from copy import deepcopy

import msgpack
import pytest

from demo_ingestion.rlin import (Archive, Rights, Downloader, catalog_from_html,
    decode_payload, export_parquet, restore_parquet, orient_score, match_series,
    match_map, point_in_time, tier_segment)

pytestmark=pytest.mark.fast


def packed(obj):
    return gzip.compress(msgpack.packb(obj,use_bin_type=True),mtime=0)


@pytest.fixture
def payload():
    ids=[str(76561198000000000+i) for i in range(10)]
    rounds=[]
    for n in range(1,14):
        rounds.append(dict(round_number=n,start_tick=n*100,freeze_end_tick=n*100+10,
            end_tick=n*100+90,winner_team_num=2 if n<=12 else 3,
            start_players=[dict(steamid=p,team_num=(2 if i<5 else 3) if n<=12 else (3 if i<5 else 2)) for i,p in enumerate(ids)],
            ct_equip_value=20000,t_equip_value=10000,kill_feed=[],damage_events=[],
            packed_players={'opaque':b'\x00\xff'},future_field=[None,2**63+1]))
    return dict(map='de_nuke',rounds=rounds,final_score='0-13',unknown={'nested':[b'bytes',2**64-1,None]})


def test_html_catalog_and_dedup(tmp_path):
    props=dict(events=[dict(eventId='e',eventName='Cup')],series=[dict(id='s',team1='A',team2='B',bestOf=3,matchTime=1,score='2-0',maps=[dict(matchId='m',mapNumber=1,mapName='de_nuke',score='0-13',winner='A')])])
    flight='a:'+json.dumps(['$', 'component', None,props])+'\n'
    html='<script>self.__next_f.push('+json.dumps([1,flight])+')</script>'
    records=catalog_from_html(html,'e')
    with Archive(tmp_path/'staging.sqlite') as a:
        a.index(records);a.index(records)
        assert a.coverage()['indexed_maps']==1
        assert a.rows('source_maps')[0]['score_orientation']=='unverified'
        assert len(a.rows('source_series'))==1
        assert not a.coverage()['ml_ready']


def test_production_schema_rejected(tmp_path):
    import sqlite3
    p=tmp_path/'baseline.sqlite';c=sqlite3.connect(p);c.execute('create table matches(id integer)');c.commit();c.close()
    before=p.read_bytes()
    with pytest.raises(ValueError,match='production|baseline'): Archive(p)
    assert before==p.read_bytes()


def test_lossless_decode_parquet_unknown_fields(payload,tmp_path):
    raw=packed(payload);obj=decode_payload(raw)
    assert obj==payload
    report=export_parquet(raw,tmp_path/'parsed')
    assert restore_parquet(tmp_path/'parsed')==payload
    assert report['raw_sha256']==hashlib.sha256(raw).hexdigest()
    assert (tmp_path/'parsed'/'original.msgpack.gz').read_bytes()==raw
    assert export_parquet(raw,tmp_path/'parsed')==report
    changed=deepcopy(payload);changed['new_schema']={'x':1}
    with pytest.raises(ValueError,match='different'):export_parquet(packed(changed),tmp_path/'parsed')
    with pytest.raises(ValueError):decode_payload(b'HTML')
    with pytest.raises(ValueError):decode_payload(raw,max_decoded_bytes=30)
    with pytest.raises(ValueError):decode_payload(packed({'unrecognized':True}))


def test_orientation_not_title_or_score(payload):
    owner={p['steamid']:('ps:A' if i<5 else 'ps:B') for i,p in enumerate(payload['rounds'][0]['start_players'])}
    result=orient_score(payload,owner)
    assert result['score']=={'ps:A':13,'ps:B':0}
    assert result['event_qc_passed']
    assert result==orient_score(payload,dict(reversed(list(owner.items()))))
    bad=deepcopy(payload);bad['rounds'][0]['start_players'][0]['steamid']=None
    assert not orient_score(bad,owner)['event_qc_passed']
    bad=deepcopy(payload);bad['rounds'].append(bad['rounds'][0])
    assert not orient_score(bad,owner)['event_qc_passed']
    bad=deepcopy(payload);bad['rounds'][0]['kill_feed']=[{'tick':999999,'attacker_steamid':next(iter(owner))}]
    assert not orient_score(bad,owner)['event_qc_passed']


def test_overtime(payload):
    owner={p['steamid']:('A' if i<5 else 'B') for i,p in enumerate(payload['rounds'][0]['start_players'])}
    first=payload['rounds'][0];payload['rounds']=[]
    for n in range(1,29):
        r=deepcopy(first);r.update(round_number=n,start_tick=100*n,freeze_end_tick=100*n+10,end_tick=100*n+90)
        phase=(n-1)//12 if n<=24 else 2+(n-25)//3
        for p in r['start_players']:p['team_num']=(2 if owner[p['steamid']]=='A' else 3) if phase%2==0 else (3 if owner[p['steamid']]=='A' else 2)
        win='A' if n<=12 or n>=25 else 'B';r['winner_team_num']=next(p['team_num'] for p in r['start_players'] if owner[p['steamid']]==win)
        payload['rounds'].append(r)
    assert orient_score(payload,owner)['score']=={'A':16,'B':12}


def test_two_level_matching_independence_and_time():
    series=dict(id='src:1',tournament_id='ps:event',team_ids=['ps:A','ps:B'],start='2026-10-11T15:00:00Z',best_of=5,score={'ps:A':3,'ps:B':0},stage='final')
    target={**series,'id':'pandascore:1711482'}
    assert match_series(series,[target])['status']=='candidate'
    assert match_series(series,[target,target])['status']=='needs_review'
    target['team_ids'].reverse()
    assert match_series(series,[target])['status']=='candidate'
    actual=dict(match_id='pandascore:1711482',map_number=2,map_name='de_inferno',score={'ps:A':13,'ps:B':7},winner='ps:A',steamids=[str(76561198000000000+i) for i in range(10)])
    expected={**actual,'id':'pandascore:game:233207'}
    evidence=[dict(origin='rlin',reference='one',reviewer='r'),dict(origin='rlin',reference='two',reviewer='r')]
    assert match_map(actual,[expected],evidence)['status']=='needs_review'
    evidence.append(dict(origin='independent-organizer',reference='score-roster',reviewer='r'))
    assert match_map(actual,[expected],evidence)['status']=='confirmed'
    expected['score']={'ps:A':7,'ps:B':13}
    assert match_map(actual,[expected],evidence)['status']=='needs_review'
    assert not point_in_time(dict(series_id='target',ended_at='2026-10-10T00:00:00Z',published_at=None),'target','2026-10-11T00:00:00Z')['event_time_correct']
    assert point_in_time(dict(series_id='old',ended_at='2026-10-10T00:00:00Z',published_at=None),'target','2026-10-11T00:00:00Z')==dict(event_time_correct=True,availability_verified=False)
    assert [tier_segment(x) for x in ['S','A','B','C','D',None]]==['Tier 1','Tier 1','Tier 2','Tier 3','excluded','tier_unverified']


class Response:
    def __init__(self,status,data=b'',headers=None):self.status_code=status;self.data=data;self.headers={'Content-Length':str(len(data)),**(headers or {})}
    def iter_content(self,chunk_size):yield self.data
    def close(self):pass


class HTTP:
    def __init__(self,responses):self.responses=list(responses);self.calls=[]
    def get(self,url,**kwargs):self.calls.append((url,kwargs));return self.responses.pop(0)


def rights():
    return Rights(reference='test://owner-agreement',reviewed_by='test',expires_at='2099-01-01T00:00:00Z',
        purposes=['automated_export','local_storage','ml_research','odds_comparison'],max_traffic_bytes=1000000,max_disk_bytes=1000000,min_interval=1)


def test_download_rights_resume_integrity(payload,tmp_path):
    raw=packed(payload);url='https://videoscdn-cs.rlin.dev/stats/test.msgpack.gz'
    with Archive(tmp_path/'s.sqlite') as a:
        http=HTTP([]);dl=Downloader(a,tmp_path/'cas',http=http,sleep=lambda _:None)
        with pytest.raises(PermissionError):dl.fetch('m',url,None,budget=10000)
        assert http.calls==[]
        part=dl.partial_path('m');part.parent.mkdir(parents=True);part.write_bytes(raw[:30]);part.with_suffix('.etag').write_text('"v1"')
        http=HTTP([Response(206,raw[30:],{'Content-Range':f'bytes 30-{len(raw)-1}/{len(raw)}','ETag':'"v1"'})]);dl.http=http
        result=dl.fetch('m',url,rights(),budget=10000)
        assert http.calls[0][1]['headers']['Range']=='bytes=30-'
        assert result['sha256']==hashlib.sha256(raw).hexdigest()
        assert dl.fetch('m',url,rights(),budget=10000)['sha256']==result['sha256']
        assert len(http.calls)==1
        dl.http=HTTP([Response(403)])
        with pytest.raises(PermissionError):dl.fetch('other',url,rights(),budget=10000)
        assert a.rows('download_log')[-1]['status']=='access_denied'


def test_download_budget_and_corruption(payload,tmp_path):
    with Archive(tmp_path/'s.sqlite') as a:
        dl=Downloader(a,tmp_path/'cas',http=HTTP([Response(200,packed(payload))]),sleep=lambda _:None)
        with pytest.raises(ValueError,match='budget'):dl.fetch('m','https://videoscdn-cs.rlin.dev/a.msgpack.gz',rights(),budget=10)
        dl.http=HTTP([Response(200,b'HTML')])
        with pytest.raises(ValueError):dl.fetch('bad','https://videoscdn-cs.rlin.dev/a.msgpack.gz',rights(),budget=1000)


def test_existing_cli_stays_outside_production(tmp_path,monkeypatch,capsys):
    from demo_ingestion.__main__ import main
    import demo_ingestion.__main__ as cli
    monkeypatch.setattr(cli,'demo_database',lambda *a,**k:pytest.fail('Production database factory called'))
    catalog=dict(event={'eventId':'e'},series=[dict(id='s',matchTime=1791730800,team1='A',team2='B',maps=[dict(matchId='m',mapNumber=1,mapName='de_cache')])],observed_at='2026-11-15T00:00:00Z')
    p=tmp_path/'catalog.json';p.write_text(json.dumps([catalog]))
    prefix=['rlin','--staging',str(tmp_path/'archive.sqlite')]
    assert main(prefix+['index','--catalog',str(p)])==0
    capsys.readouterr()
    assert main(prefix+['download','--root',str(tmp_path/'cas')])==0
    result=json.loads(capsys.readouterr().out)
    assert result['dry_run'] and result['selected_maps']==1 and result['batch_enabled'] is False


def test_rate_limit_restart_and_denial_persists(payload,tmp_path):
    raw=packed(payload);url='https://videoscdn-cs.rlin.dev/a.msgpack.gz';waits=[]
    with Archive(tmp_path/'s.sqlite') as a:
        dl=Downloader(a,tmp_path/'cas',http=HTTP([Response(429,headers={'Retry-After':'2'}),Response(200,raw)]),sleep=waits.append)
        result=dl.fetch('m',url,rights(),budget=100000)
        assert 2 in waits and result['sha256']==hashlib.sha256(raw).hexdigest()
        dl.http=HTTP([Response(403)])
        with pytest.raises(PermissionError):dl.fetch('denied',url,rights(),budget=100000)
        restarted=Downloader(a,tmp_path/'cas',http=HTTP([]),sleep=lambda _:None)
        with pytest.raises(PermissionError):restarted.fetch('next',url,rights(),budget=100000)
        assert not restarted.http.calls


def test_resume_mismatched_validator_and_unknown_tier(payload,tmp_path):
    raw=packed(payload)
    with Archive(tmp_path/'s.sqlite') as a:
        dl=Downloader(a,tmp_path/'cas',http=HTTP([Response(206,raw[30:],{'Content-Range':f'bytes 30-{len(raw)-1}/{len(raw)}','ETag':'changed'})]),sleep=lambda _:None)
        part=dl.partial_path('m');part.parent.mkdir(parents=True);part.write_bytes(raw[:30]);part.with_suffix('.etag').write_text('old')
        with pytest.raises(ValueError,match='validator'):dl.fetch('m','https://videoscdn-cs.rlin.dev/a.msgpack.gz',rights(),budget=10000)
    assert tier_segment('unknown')=='tier_unverified'


@pytest.mark.parametrize('mutation,reason',[
    (lambda p:p['rounds'][0].update(winner_team_num=0),'winner'),
    (lambda p:p['rounds'][0].update(end_tick=0),'ticks'),
    (lambda p:p['rounds'][1].update(start_tick=150),'ticks'),
    (lambda p:p['rounds'][0]['start_players'][0].update(team_num=3),'sides'),
    (lambda p:p['rounds'][0].update(kill_feed=[{'tick':120},{'tick':120}]),'duplicate_kills'),
])
def test_qc_edge_cases(payload,mutation,reason):
    owner={p['steamid']:('A' if i<5 else 'B') for i,p in enumerate(payload['rounds'][0]['start_players'])}
    mutation(payload)
    assert reason in orient_score(payload,owner)['errors']


def test_optional_economy_missing_and_early_terminal(payload):
    owner={p['steamid']:('A' if i<5 else 'B') for i,p in enumerate(payload['rounds'][0]['start_players'])}
    del payload['rounds'][0]['ct_equip_value']
    assert not orient_score(payload,owner)['groups']['economy']
    r=deepcopy(payload['rounds'][-1]);r.update(round_number=14,start_tick=1400,freeze_end_tick=1410,end_tick=1490,winner_team_num=2)
    payload['rounds'].append(r)
    assert 'early_terminal' in orient_score(payload,owner)['errors']


def test_review_cannot_confirm_boolean_claim(tmp_path):
    from demo_ingestion.rlin_cli import review
    with Archive(tmp_path/'s.sqlite') as a:
        with pytest.raises(ValueError):review(a,dict(table='pandascore_game_links',source_id='s',target_id='pandascore:game:1',reference='url',origin='external',reviewed_by='r',reviewed_at='2026-11-15T00:00:00Z',independent_verified=True))


def test_game_cannot_attach_to_wrong_series():
    source=dict(map_number=1,map_name='de_nuke',score={'A':13,'B':0},winner='A',match_id='pandascore:1',steamids=[str(76561198000000000+i) for i in range(10)])
    target={**source,'id':'pandascore:game:1','match_id':'pandascore:2'}
    ev=[dict(origin=o,reference='url',reviewer='r') for o in ('rlin','organizer')]
    assert match_map(source,[target],ev)['status']=='needs_review'


def test_atomic_manifest_retries_transient_windows_lock(tmp_path,monkeypatch):
    from pathlib import Path
    from demo_ingestion.rlin import atomic_json
    original=Path.replace;attempts=[]
    def locked(self,target):
        attempts.append(1)
        if len(attempts)<3:raise PermissionError('simulated scanner lock')
        return original(self,target)
    monkeypatch.setattr(Path,'replace',locked)
    atomic_json(tmp_path/'manifest.json',{'complete':True})
    assert json.loads((tmp_path/'manifest.json').read_text())=={'complete':True}


def test_admission_requires_all_independent_stages(payload):
    from demo_ingestion.rlin import admission
    owner={p['steamid']:('A' if i<5 else 'B') for i,p in enumerate(payload['rounds'][0]['start_players'])}
    qc=orient_score(payload,owner);qc.update(raw_sha256='a'*64)
    m=dict(downloaded=True,parsed=True,event_qc_passed=True,series_matched=True,map_matched=True,
        independent_verified=True,tier_verified=True,tier='Tier 3',raw_sha256='a'*64,
        parse_manifest={'raw_sha256':'a'*64},qc=qc,mapName='de_nuke',mapNumber=1,
        verification=dict(map_name='de_nuke',map_number=1,score={'A':13,'B':0},steamids=list(owner),ended_at='2026-10-01T00:00:00Z'))
    assert admission(m)['ml_ready']
    assert admission(m)['availability_verified'] is False
    for key in ('downloaded','parsed','event_qc_passed','series_matched','map_matched','independent_verified','tier_verified'):
        changed=deepcopy(m);changed[key]=False
        assert not admission(changed)['ml_ready']
    m['verification']['score']={'A':0,'B':13}
    assert not admission(m)['ml_ready']


def test_candidate_discovery_never_verifies_tier_or_links(tmp_path):
    from demo_ingestion.rlin_cli import suggest
    import sqlite3
    db=tmp_path/'baseline.sqlite';c=sqlite3.connect(db)
    c.executescript('create table teams(id,source_key,name);create table tournaments(id,source_key,name,tier);create table matches(id,source_key,team_a,team_b,tournament_id,start,status,best_of);')
    c.executemany('insert into teams values(?,?,?)',[(1,'pandascore:10','A'),(2,'pandascore:11','B')]);c.execute("insert into tournaments values(1,'pandascore:20','Cup','C')");c.execute("insert into matches values(1,'pandascore:100',1,2,1,'2026-10-11T15:00:00Z','finished',3)");c.commit();c.close()
    before=db.read_bytes()
    with Archive(tmp_path/'stage.sqlite') as a:
        a.put('source_series','s',dict(id='s',team1='A',team2='B',matchTime=1791730800,bestOf=3))
        result=suggest(a,db)
        assert result['unique_candidates']==1
        assert not a.rows('pandascore_match_links')
        assert a.rows('matching_review_queue')[0]['candidates'][0]['suggested_tier']=='Tier 3'
    assert db.read_bytes()==before


def test_metadata_resolution_is_authorized_and_bounded(tmp_path):
    body=json.dumps({'matchId':'hltv-1-m1','statsUrl':'https://videoscdn-cs.rlin.dev/a.msgpack.gz'}).encode()
    with Archive(tmp_path/'s.sqlite') as a:
        http=HTTP([Response(200,body)])
        dl=Downloader(a,tmp_path/'raw',http=http,sleep=lambda _:None)
        with pytest.raises(PermissionError):dl.metadata('hltv-1-m1',None,budget=10000)
        assert http.calls==[]
        assert dl.metadata('hltv-1-m1',rights(),budget=10000)['matchId']=='hltv-1-m1'
        assert 'api/matches/hltv-1-m1' in http.calls[0][0]


def test_research_pilot_does_not_require_odds_permission():
    r=rights();r.scope='research_pilot';r.max_maps=20;r.allowed_map_ids=['hltv-1-m1']
    r.purposes=['ml_research','local_storage','automated_pilot_download']
    r.validate()
    r.authorize_map('hltv-1-m1')
    with pytest.raises(PermissionError):r.authorize_map('hltv-2-m1')
    r.allowed_map_ids=['hltv-'+str(i)+'-m1' for i in range(21)]
    with pytest.raises(PermissionError):r.validate()


def test_research_use_alone_does_not_authorize_automated_download(tmp_path):
    r=rights();r.scope='research_pilot';r.max_maps=20;r.allowed_map_ids=['hltv-1-m1'];r.purposes=['ml_research','local_storage']
    with Archive(tmp_path/'s.sqlite') as a:
        http=HTTP([]);dl=Downloader(a,tmp_path/'raw',http=http,sleep=lambda _:None)
        with pytest.raises(PermissionError):dl.metadata('hltv-1-m1',r,budget=10000)
        assert http.calls==[]


def test_research_archive_is_whitelisted_and_separate_from_odds():
    r=rights();r.scope='research_archive';r.max_maps=844;r.allowed_map_ids=['hltv-1-m1'];r.purposes=['ml_research','local_storage','automated_research_export']
    r.validate();r.authorize_map('hltv-1-m1')
    with pytest.raises(PermissionError):r.authorize_map('hltv-9-m1')
    r.allowed_map_ids=['hltv-'+str(i)+'-m1' for i in range(845)]
    with pytest.raises(PermissionError):r.validate()


def test_native_rlin_side_labels_and_touching_round_boundaries(payload):
    owner={p['steamid']:('A' if i<5 else 'B') for i,p in enumerate(payload['rounds'][0]['start_players'])}
    for i,r in enumerate(payload['rounds']):
        for p in r['start_players']:
            side=p.pop('team_num');p['side']='T' if side==2 else 'CT'
        r['round_end_tick']=r['end_tick']
        if i+1<len(payload['rounds']):r['end_tick']=payload['rounds'][i+1]['start_tick']
    result=orient_score(payload,owner)
    assert result['event_qc_passed'] and result['score']=={'A':13,'B':0}


def test_overtime_may_start_on_either_observed_side(payload):
    owner={p['steamid']:('A' if i<5 else 'B') for i,p in enumerate(payload['rounds'][0]['start_players'])}
    seed=deepcopy(payload['rounds'][0]);payload['rounds']=[]
    for n in range(1,29):
        r=deepcopy(seed);r.update(round_number=n,start_tick=n*100,freeze_end_tick=n*100+10,end_tick=n*100+90)
        phase=(n-1)//12 if n<=24 else 1+(n-25)//3
        for p in r['start_players']:p['team_num']=(2 if owner[p['steamid']]=='A' else 3) if phase%2==0 else (3 if owner[p['steamid']]=='A' else 2)
        win='A' if n<=12 or n>=25 else 'B';r['winner_team_num']=next(p['team_num'] for p in r['start_players'] if owner[p['steamid']]==win)
        payload['rounds'].append(r)
    assert orient_score(payload,owner)['event_qc_passed']


def test_native_source_metrics_are_diagnostic_not_training(payload):
    from demo_ingestion.rlin_features import source_map_metrics
    players=payload['rounds'][0]['start_players']
    metadata=dict(matchId='hltv-1-m1',metadata=dict(hltvMatchId='1',mapNumber=1,playerTeams=[dict(steamid=p['steamid'],teamHltvTeamId='1' if i<5 else '2') for i,p in enumerate(players)]))
    result=source_map_metrics(payload,metadata,'a'*64)
    assert result['research_only'] and not result['ml_ready'] and not result['independent_map_verified']
    assert len(result['teams']['hltv:team:1'])==21
    assert len(result['players'][players[0]['steamid']])==6
    assert all(len(v)==2 for v in result['pairs'].values())
    assert result==source_map_metrics(payload,metadata,'a'*64)
    assert result['provenance']['end'] is None and result['provenance']['available_at'] is None
    # Missing source participant is not repaired from the complete metadata roster.
    payload['rounds'][0]['start_players'].pop()
    with pytest.raises(ValueError,match='QC'):source_map_metrics(payload,metadata,'a'*64)

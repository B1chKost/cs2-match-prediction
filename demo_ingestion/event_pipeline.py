"""Read-only audit and reviewed Parquet -> canonical map -> feature CLI.

python -m demo_ingestion.event_pipeline --output reports/event_v1/audit.json
python -m demo_ingestion.event_pipeline --parsed PATH --crosswalk review.json --output NEW.json
"""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import sqlite3

from .event_features import match_candidates, quality_control, map_features, aggregate_history


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def read_tables(path):
    import pyarrow.parquet as pq
    path=Path(path).resolve(); manifest=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('status')!='success': raise ValueError('Parser did not succeed')
    tables={}
    for name,meta in manifest['tables'].items():
        if not name.replace('_','').isalnum(): raise ValueError('Unsafe table name')
        file=path/(name+'.parquet')
        if not meta.get('sha256') or digest(file)!=meta['sha256']: raise ValueError('Parquet checksum mismatch: '+name)
        # Preserve Arrow nulls as None and uint64 identities as integers.
        # A pandas nullable round column otherwise becomes float NaN, defeating
        # canonical_map's exclusion of unassigned warmup/post-round events.
        tables[name]=pq.read_table(file).to_pylist()
    return tables,manifest


def canonical_map(tables,manifest,expected):
    """expected is independently reviewed metadata, including SteamID -> team.

    Side identity is derived afresh per round from ten freeze snapshots, never
    copied from the expected score. Missing/contradictory observations fail QC.
    Availability and map end remain external evidence, not header guesses.
    """
    card=deepcopy(expected)
    card.update(demo_hash=manifest['input_sha256'],parser_version=manifest['parser_version'],
                technical_status=manifest['status'],rounds=[],kills=[],damages=[],mapping_verified=False)
    card['start']=manifest.get('played_at')
    card['map_name']=manifest.get('header',{}).get('map_name',expected['map_name'])
    owner={p:t for t,players in expected['teams'].items() for p in players}
    def side_name(value):
        return {'counter-terrorist':'ct','terrorist':'t','ct':'ct','t':'t'}.get(value)
    for raw in tables.get('rounds',[]):
        n=raw['round_num']; states=[s for s in tables.get('freeze_states',[]) if s.get('round_num')==n]
        side_teams={}; participants={}
        for side in ('ct','t'):
            players=[s['steamid'] for s in states if side_name(s.get('side'))==side]
            owners={owner.get(p) for p in players}
            team=next(iter(owners)) if len(owners)==1 and None not in owners and len(set(players))==5 else None
            side_teams[side]=team
            if team: participants[team]=sorted(players)
        r={k:raw.get(k) for k in ('round_num','start_tick','freeze_end_tick','end_tick')}
        r.update(ct=side_teams['ct'],t=side_teams['t'],winner=side_teams.get(side_name(raw.get('winner_side'))),participants=participants,equipment={})
        for e in tables.get('round_economy',[]):
            team=side_teams.get(side_name(e.get('side')))
            if e.get('round_num')==n and e.get('n_players')==5 and team:
                if team in r['equipment']: raise ValueError('Duplicate economy row')
                r['equipment'][team]=e['equipment_value']
        card['rounds'].append(r)
    card['teams']={t:sorted(ps) for t,ps in expected['teams'].items()}
    for table,target in (('kills','kills'),('damages','damages')):
        for e in tables.get(table,[]):
            if e.get('round_num') is None: continue  # unassigned warmup/post-round stays excluded
            event=dict(round_num=e['round_num'],tick=e['tick'],attacker=e.get('attacker_steamid'),victim=e.get('victim_steamid'))
            if table=='kills': event.update(assister=e.get('assister_steamid'),assist_flash=e.get('assist_flash'))
            else: event.update(damage=e.get('dmg_health'),utility=e.get('weapon') in ('hegrenade','inferno','molotov'))
            card[target].append(event)
    card['score']={t:sum(r['winner']==t for r in card['rounds']) for t in card['teams']}
    card['winner']=max(card['score'],key=card['score'].get)
    candidate=deepcopy(expected); candidate['teams']=card['teams']
    matching=match_candidates(card,[candidate])
    card['mapping_verified']=matching['status']=='verified'
    card['matching']=matching
    # Completeness requires explicit reviewed declaration, not just file existence.
    card['completeness']={k:expected.get('completeness',{}).get(k) is True and table in tables
                          for k,table in (('kills','kills'),('damages','damages'),('economy','round_economy'),('flash_assists','kills'))}
    return card


def write_result(path,result):
    path=Path(path); encoded=json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if path.exists():
        if path.read_text(encoding='utf-8')!=encoded: raise ValueError('Refusing to replace a different result')
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream: stream.write(encoded)


def audit_database(db):
    """sqlite mode=ro; no schema creation, ORM migrations or credentials."""
    path=Path(db).resolve(); before=digest(path)
    c=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True); c.row_factory=sqlite3.Row
    now=datetime.now(timezone.utc)
    try:
        demos=[dict(r) for r in c.execute('select * from demo_files')]
        runs=[dict(r) for r in c.execute("select * from parser_runs where status='success' order by finished_at desc")]
        latest={}
        for r in runs: latest.setdefault(r['demo_file_id'],r)
        diagnostics=[]; active=set()
        for demo_id,run in sorted(latest.items()):
            demo=next(d for d in demos if d['id']==demo_id)
            if not demo['local_path'] or digest(demo['local_path'])!=run['input_sha256']:
                raise ValueError('Raw demo checksum mismatch')
            tables,m=read_tables(run['output_path'])
            ids={s['steamid'] for s in tables.get('freeze_states',[]) if s.get('steamid')}
            active.update(ids)
            rounds=tables['rounds']
            diagnostic=dict(demo_id=demo_id,parser_run=run['id'],input_sha256=m['input_sha256'],
                            parser_version=m['parser_version'],map_name=m.get('header',{}).get('map_name'),
                            tables={k:len(v) for k,v in tables.items()},active_ids=sorted(ids),
                            round_sequence=[r['round_num'] for r in rounds],
                            side_score=dict(Counter(r.get('winner_side') for r in rounds)),
                            qc_passed=False,ml_ready=False,reasons=['no_verified_pandascore_crosswalk','no_independent_final_score','no_verified_team_membership','unknown_publication_time'])
            economy=tables.get('round_economy',[])
            diagnostic['raw_economy_examples']=economy[:4]
            diagnostics.append(diagnostic)
        links=Counter(dict(r)['status'] for r in c.execute('select status from demo_match_links'))
        groups={}
        for label,query in {
            'teams':"select t.source_key key,count(*) known_maps from match_maps mm join matches m on mm.match_id=m.id join teams t on t.id=m.team_a or t.id=m.team_b where mm.status='finished' group by t.id",
            'tournaments':"select t.source_key key,count(*) known_maps from match_maps mm join matches m on mm.match_id=m.id join tournaments t on t.id=m.tournament_id where mm.status='finished' group by t.id",
            'months':"select substr(m.start,1,7) key,count(*) known_maps from match_maps mm join matches m on mm.match_id=m.id where mm.status='finished' group by substr(m.start,1,7)"}.items():
            groups[label]=[dict(r)|{'verified_event_maps':0} for r in c.execute(query)]
        report=dict(as_of=now.isoformat(),database_sha256=before,indexed_files=len(demos),
                    raw_files_present=sum(bool(d['local_path']) and Path(d['local_path']).is_file() for d in demos),
                    successful_parser_runs=len(runs),parsed_distinct_files=len(latest),qc_passed_maps=0,
                    confirmed_links=links.get('confirmed',0),verified_event_maps=0,verified_teams=0,verified_players=0,
                    observed_active_steamids=len(active),registered_players=c.execute('select count(*) from players').fetchone()[0],
                    demo_date_min=min(d['played_at'] for d in demos if d['played_at']),
                    demo_date_max=max(d['played_at'] for d in demos if d['played_at']),
                    pandascore_period=dict(c.execute('select min(start) first_start,max(start) last_start from matches where demo=0').fetchone()),
                    recent_files={str(days):sum(now-timedelta(days=days)<=datetime.fromisoformat(d['played_at'])<now for d in demos if d['played_at']) for days in (30,90,180)},
                    link_statuses=dict(links),diagnostics=diagnostics,coverage=groups,
                    missing_groups={k:1.0 for k in ('economy','team','players','interactions')},
                    missing_denominator='Both parsed files: zero verified complete professional maps; not a population estimate')
    finally: c.close()
    if before!=digest(path): raise ValueError('Source database changed during audit')
    report['production_database_unchanged']=True
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',default='data/cs2.db'); p.add_argument('--parsed'); p.add_argument('--crosswalk'); p.add_argument('--output',required=True)
    p.add_argument('--history',help='JSON list of reviewed canonical maps')
    p.add_argument('--target',help='JSON: team_ids, prediction_time, target_match_id, optional days/roster')
    a=p.parse_args()
    if a.history:
        if not a.target: p.error('--history requires --target')
        cards=json.loads(Path(a.history).read_text(encoding='utf-8'))
        target=json.loads(Path(a.target).read_text(encoding='utf-8'))
        result=aggregate_history(cards,**target)
    elif a.parsed:
        if not a.crosswalk: p.error('--parsed requires independently reviewed --crosswalk JSON')
        tables,m=read_tables(a.parsed)
        card=canonical_map(tables,m,json.loads(Path(a.crosswalk).read_text(encoding='utf-8')))
        result={'canonical_map':card,'qc':quality_control(card)}
        if result['qc']['qc_passed']: result['features']=map_features(card)
    else: result=audit_database(a.db)
    write_result(a.output,result)
    if a.parsed and not result['qc']['qc_passed']: raise SystemExit(2)


if __name__=='__main__': main()

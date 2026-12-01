"""rlin subcommands of the existing demo_ingestion CLI; separate staging only."""
import json
from pathlib import Path
import time

from .rlin import (Archive, Rights, Downloader, catalog_from_html, stamp, sha,
                  atomic_json, decode_payload, export_parquet, orient_score,
                  match_series, match_map, instant, tier_segment, VERSION)
from .rlin import admission


def configure(commands):
    r=commands.add_parser('rlin',help='Isolated archive; downloads require owner rights')
    r.add_argument('--staging',default='data/rlin_staging/archive.sqlite')
    sub=r.add_subparsers(dest='rlin_command',required=True)
    audit=sub.add_parser('catalog-audit')
    audit.add_argument('--output',required=True);audit.add_argument('--live-metadata',action='store_true')
    audit.add_argument('--max-pages',type=int,default=26);audit.add_argument('--max-bytes',type=int,default=32_000_000)
    ix=sub.add_parser('index');ix.add_argument('--catalog',required=True)
    meta=sub.add_parser('metadata');meta.add_argument('--file',required=True)
    dl=sub.add_parser('download')
    dl.add_argument('--root',default='data/rlin_staging/raw');dl.add_argument('--execute',action='store_true')
    dl.add_argument('--agreement');dl.add_argument('--budget',type=int)
    for name in ('since','until','tier','tournament','series','map'):dl.add_argument('--'+name)
    parse=sub.add_parser('parse');parse.add_argument('--payload',required=True);parse.add_argument('--output',required=True);parse.add_argument('--map',required=True)
    qc=sub.add_parser('qc');qc.add_argument('--payload',required=True);qc.add_argument('--owners',required=True);qc.add_argument('--map',required=True)
    mt=sub.add_parser('match');mt.add_argument('--level',choices=['series','map'],required=True);mt.add_argument('--input',required=True)
    rv=sub.add_parser('review');rv.add_argument('--file',required=True)
    cov=sub.add_parser('coverage');cov.add_argument('--output');cov.add_argument('--as-of')
    discovery=sub.add_parser('suggest');discovery.add_argument('--pandascore-db',required=True)


def suggest(a,pandascore_db):
    """Read-only candidate DISCOVERY by names/time/BO, never identity confirmation.
    Suggested real PandaScore tiers remain separate from verified source tiers.
    """
    import sqlite3
    from collections import defaultdict
    from datetime import datetime,timezone
    c=sqlite3.connect(Path(pandascore_db).resolve().as_uri()+'?mode=ro',uri=True);c.row_factory=sqlite3.Row
    try:
        targets=[dict(r) for r in c.execute("select m.source_key,m.start,m.best_of,a.name team_a,b.name team_b,a.source_key team_a_id,b.source_key team_b_id,t.source_key tournament_id,t.name tournament_name,t.tier from matches m join teams a on a.id=m.team_a join teams b on b.id=m.team_b left join tournaments t on t.id=m.tournament_id where m.status='finished' and m.source_key like 'pandascore:%'")]
    finally:c.close()
    lookup=defaultdict(list)
    for t in targets:lookup[frozenset((t['team_a'].casefold(),t['team_b'].casefold()))].append(t)
    counts={'unique_candidates':0,'ambiguous':0,'no_candidates':0}
    for s in a.rows('source_series'):
        found=[]
        if s.get('matchTime'):
            date=datetime.fromtimestamp(s['matchTime'],timezone.utc)
            for t in lookup[frozenset((str(s.get('team1')).casefold(),str(s.get('team2')).casefold()))]:
                if s.get('bestOf')==t['best_of'] and abs((date-instant(t['start'])).total_seconds())<=3600:
                    found.append({**t,'suggested_tier':tier_segment(t['tier'])})
        counts['unique_candidates' if len(found)==1 else 'ambiguous' if found else 'no_candidates']+=1
        a.put('matching_review_queue','series:'+s['id'],dict(id=s['id'],level='series',status='needs_review',candidates=found,
            reason='Discovery only; canonical aliases, event, stage, score and independent evidence still required',rules_version=VERSION))
    return counts


def collect_catalog(folder,live=False,max_pages=26,max_bytes=32_000_000):
    """Only 26 public HTML pages; no payload/API enumeration. Reuses snapshots."""
    from .http import PublicHTTP,small_bytes
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    http=PublicHTTP();catalogs=[];requests=[];used=0
    def fetch(eid):
        nonlocal used
        file=folder/('event-'+eid+'.html')
        if file.exists():data=file.read_bytes();status='cached'
        else:
            if not live:raise ValueError('No snapshot; live metadata requires --live-metadata')
            if used>=max_bytes:raise ValueError('Catalog metadata budget exceeded')
            time.sleep(.85)
            data=small_bytes(http,'https://cs.rlin.dev/pro-games?event='+eid,min(2_000_000,max_bytes-used))
            file.write_bytes(data);status='http_success';used+=len(data)
        requests.append(dict(event_id=eid,file=file.name,bytes=len(data),sha256=sha(data),status=status,observed_at=stamp()))
        atomic_json(folder/'manifest.json',dict(requests=requests,new_bytes=used,schema_version=VERSION))
        return catalog_from_html(data.decode('utf-8'),eid)
    first=fetch('8050');events=first['events']
    if len(events)>max_pages:raise ValueError('Catalog page budget below event count')
    for event in events:
        eid=str(event['eventId']);catalogs.append(first if eid=='8050' else fetch(eid))
    atomic_json(folder/'catalogs.json',catalogs)
    return dict(catalogs=str(folder/'catalogs.json'),tournaments=len(catalogs),series=sum(len(c['series']) for c in catalogs),
                listed_maps=sum(len(s.get('maps',[])) for c in catalogs for s in c['series']),downloaded_event_payloads=0,new_metadata_bytes=used)


def attach_metadata(a,m):
    key=m['matchId'];rows={r['id']:r for r in a.rows('source_maps')}
    if key not in rows:raise ValueError('Index source map before metadata')
    row=rows[key];row.update(metadata=m,payload_url=m.get('statsUrl'),payload_presence='metadata_link_only',
                             metadata_sha256=sha(json.dumps(m,sort_keys=True).encode()))
    a.put('source_maps',key,row)
    for p in m.get('metadata',{}).get('playerTeams',[]):
        pid=p.get('steamid');tid=p.get('teamHltvTeamId')
        if isinstance(pid,str) and pid.isdigit():a.put('source_players',pid,{'id':pid,'metadata':p})
        if tid:a.put('source_teams',str(tid),{'id':str(tid),'name':p.get('teamName'),'namespace':'hltv'})


def review(a,r):
    table=r['table']
    if table not in ('canonical_team_links','canonical_player_links','pandascore_match_links','pandascore_game_links'):raise ValueError('Not a review link table')
    for key in ('source_id','target_id','reference','origin','reviewed_by','reviewed_at'):
        if not r.get(key):raise ValueError('Review evidence missing '+key)
    instant(r['reviewed_at'])
    if table=='pandascore_game_links':
        verification=r.get('verification',{})
        if not r.get('independent_verified') or r['origin']=='rlin' or not str(r['target_id']).startswith('pandascore:game:'):raise ValueError('Independent map verification required')
        required=('match_id','map_number','map_name','score','winner','steamids','ended_at')
        if not all(verification.get(k) for k in required) or len(set(verification['steamids']))!=10:raise ValueError('Independent score, roster and parent match verification required')
        series_links={v['source_id']:v['target_id'] for v in a.rows('pandascore_match_links')}
        m=next((m for m in a.rows('source_maps') if m['id']==r['source_id']),None)
        if m is None or series_links.get(m['series_id'])!=verification['match_id']:raise ValueError('Review parent match is not confirmed')
        instant(verification['ended_at'])
    r={**r,'status':'confirmed','rules_version':VERSION}
    existing=next((v for v in a.rows(table) if v['source_id']==r['source_id']),None)
    if existing and existing['target_id']!=r['target_id']:raise ValueError('Conflicting confirmed link; resolve existing review explicitly')
    a.put(table,r['source_id'],r);a.put('matching_evidence',sha(json.dumps(r,sort_keys=True).encode()),r)
    maps=a.rows('source_maps')
    for m in maps:
        if table=='pandascore_match_links' and m['series_id']==r['source_id']:
            m['series_matched']=True;m['pandascore_match_id']=r['target_id']
            if r.get('pandascore_tier'):
                m['tier']=tier_segment(r['pandascore_tier']);m['tier_verified']=m['tier']!='tier_unverified'
        if table=='pandascore_game_links' and m['id']==r['source_id']:
            m['map_matched']=True;m['independent_verified']=True;m['pandascore_game_id']=r['target_id'];m['verification']=r['verification']
        m.update(admission(m))
        a.put('source_maps',m['id'],m)
    return r


def run(args):
    if args.db:raise ValueError('rlin uses --staging, never the production --db option')
    if args.rlin_command=='catalog-audit':return collect_catalog(args.output,args.live_metadata,args.max_pages,args.max_bytes)
    with Archive(args.staging) as a:
        command=args.rlin_command
        if command=='index':
            catalogs=json.loads(Path(args.catalog).read_text(encoding='utf-8'))
            for c in catalogs:a.index(c)
            return a.coverage()
        if command=='suggest':return suggest(a,args.pandascore_db)
        if command=='metadata':
            m=json.loads(Path(args.file).read_text(encoding='utf-8'));attach_metadata(a,m);return {'metadata_indexed':m['matchId']}
        if command=='coverage':
            result=a.coverage(args.as_of)
            result['source_players']=len(a.rows('source_players'));result['source_teams']=len(a.rows('source_teams'))
            if args.output:
                folder=Path(args.output);folder.mkdir(parents=True,exist_ok=True)
                atomic_json(folder/'coverage.json',result)
                for table in ('source_tournaments','source_series','source_maps','source_players','source_teams','matching_review_queue','matching_evidence'):
                    atomic_json(folder/(table+'.json'),a.rows(table))
            return result
        if command=='download':
            maps=a.rows('source_maps')
            def selected(m):
                if any(getattr(args,k) and str(m.get(field))!=getattr(args,k) for k,field in [('tier','tier'),('tournament','tournament_id'),('series','series_id'),('map','id')]):return False
                if args.since or args.until:
                    from datetime import datetime,timezone
                    if not m.get('series_time'):return False
                    dt=datetime.fromtimestamp(m['series_time'],timezone.utc)
                    if args.since and dt<instant(args.since) or args.until and dt>=instant(args.until):return False
                return m.get('tier')!='excluded'
            maps=[m for m in maps if selected(m)]
            plan=dict(dry_run=not args.execute,batch_enabled=False,selected_maps=len(maps),
                      payload_urls_known=sum(bool(m.get('payload_url')) for m in maps),map_ids=[m['id'] for m in maps],
                      estimated_bytes=None,reason='No owner agreement configured; payload sizes not guessed')
            if not args.execute:return plan
            if not args.agreement or args.budget is None:raise PermissionError('Explicit agreement and traffic budget required')
            rights=Rights(**json.loads(Path(args.agreement).read_text()));rights.validate()
            dl=Downloader(a,args.root);results=[]
            for m in maps:
                if not m.get('payload_url'):
                    attach_metadata(a,dl.metadata(m['id'],rights,args.budget))
                    m=next(r for r in a.rows('source_maps') if r['id']==m['id'])
                    if not m.get('payload_url'):raise ValueError('Source metadata has no event payload URL')
                result=dl.fetch(m['id'],m['payload_url'],rights,args.budget);results.append(result)
                m.update(downloaded=True,raw_sha256=result['sha256'],downloaded_at=result['downloaded_at']);m.update(admission(m));a.put('source_maps',m['id'],m)
            return dict(downloaded=len(results),manifest=results)
        if command in ('parse','qc'):
            raw=Path(args.payload).read_bytes();maps={m['id']:m for m in a.rows('source_maps')}
            if args.map not in maps:raise ValueError('Unknown source map')
            m=maps[args.map]
            if command=='parse':
                result=export_parquet(raw,args.output);m.update(parsed=True,parse_manifest=result,parsed_at=stamp())
            else:
                result=orient_score(decode_payload(raw),json.loads(Path(args.owners).read_text()));result['raw_sha256']=sha(raw);m.update(event_qc_passed=result['event_qc_passed'],qc=result)
            m.update(admission(m))
            a.put('source_maps',args.map,m);return result
        if command=='review':return review(a,json.loads(Path(args.file).read_text()))
        if command=='match':
            spec=json.loads(Path(args.input).read_text());result=match_series(spec['source'],spec['candidates']) if args.level=='series' else match_map(spec['source'],spec['candidates'],spec.get('evidence',[]))
            key=spec['source']['id'];a.put('matching_review_queue',args.level+':'+key,dict(id=key,level=args.level,result=result))
            return result
    raise ValueError('Unknown rlin command')

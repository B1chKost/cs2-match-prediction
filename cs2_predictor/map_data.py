"""Read-only adapters: source catalog -> series, QC maps, event references.

No PandaScore game ID is required. Raw events remain in existing CAS/Parquet.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

from .maps import name_key, join_series, instant, SCHEMAS


# Explicit source-ID corrections, not a fuzzy alias resolver. Academy IDs differ.
HISTORY_ID_REPAIRS={
    'pandascore:130564':('Team Falcons','Falcons','hltv:team:11283'),
    'pandascore:131505':('Aurora Gaming','Aurora','hltv:team:11861'),
    'pandascore:136955':('FUT Esports','FUT','hltv:team:13286'),
    'pandascore:133458':('BetBoom Team','BETBOOM','hltv:team:12394'),
}


def repair_confirmed_history(data,raw,cutoff='2026-10-26T00:00:00Z'):
    """Repair four observed ID omissions using the existing unique series JOIN.

    Require repeated tournament/time/BO/named-winner corroboration and consistent
    local HLTV identities. No SQLite write, no guessed academy/roster identity.
    This is retrospective identity evidence, not a historical identity snapshot.
    """
    fixed=deepcopy(data);candidates=[]
    aliases={name_key(old):new for old,new,_ in HISTORY_ID_REPAIRS.values()}
    def alias(value):return aliases.get(name_key(value),value)
    for key,p in sorted(raw.items()):
        ops=[o['opponent'] for o in p.get('opponents',[]) if o.get('opponent')]
        start=p.get('scheduled_at') or p.get('begin_at')
        if p.get('status')!='finished' or len(ops)!=2 or not start or instant(start)>=instant(cutoff):continue
        candidates.append(dict(id=key,teams=[alias(o['name']) for o in ops],
            event=((p.get('league',{}).get('name') or '')+' '+(p.get('serie',{}).get('full_name') or '')).strip(),
            stage=p.get('tournament',{}).get('name',''),start=start))
    sources=[l['source'] for l in data['links'] if instant(l['source']['start'])<instant(cutoff)]
    joins=join_series(sources,candidates)
    series={str(s['rlin_series_id']):s for s in data['series']}
    evidence=defaultdict(list);parents={};names=defaultdict(set)
    for r in data['records']:
        for side in ('team_a','team_b'):names[name_key(r[side+'_name'])].add(r[side])
    for link in joins:
        if link['status']!='matched':continue
        key=link['pandascore_id'];p=raw[key];s=series[str(link['rlin_id'])]
        ops=[o['opponent'] for o in p['opponents']]
        winner=next((alias(o['name']) for o in ops if o['id']==p.get('winner_id')),None)
        if p.get('number_of_games')!=s.get('best_of') or not winner or name_key(winner)!=name_key(s.get('winner') or ''):continue
        parents[key]='rlin:'+str(link['rlin_id'])
        for o in ops:
            source_id='pandascore:'+str(o['id'])
            if source_id not in HISTORY_ID_REPAIRS:continue
            old,new,canonical=HISTORY_ID_REPAIRS[source_id]
            if name_key(o['name'])!=name_key(old) or names[name_key(new)]!={canonical}:continue
            evidence[source_id].append(dict(pandascore_match=key,rlin_series=str(link['rlin_id']),
                start=link['source']['start'],best_of=s['best_of'],named_winner=winner,
                method='existing_unique_series_join+explicit_name_variant+BO+named_winner'))
    audit={}
    for key,(old,new,canonical) in HISTORY_ID_REPAIRS.items():
        ev=evidence[key];existing=fixed['teams'].get(key,{})
        if existing.get('conflict') or (existing.get('canonical') and existing['canonical']!=canonical):
            raise ValueError('Conflicting confirmed team ID: '+key)
        accepted=len(ev)>=2
        audit[key]=dict(source_name=old,rlin_name=new,canonical=canonical,accepted=accepted,evidence=ev,
                        reason='repeated unique BO/winner corroboration' if accepted else 'insufficient corroboration')
        if accepted:fixed['teams'][key]=dict(canonical=canonical,conflict=False,source_ids=[canonical],evidence=ev)
    for r in [*[h for h in fixed['history'] if h.get('source_kind')=='pandascore'],*fixed.get('fixtures',[])]:
        for side in ('team_a','team_b'):
            r[side]=fixed['teams'].get(r[side],{}).get('canonical') or r[side]
        if r['id'] in parents:r['series_id']=parents[r['id']]
    if 'counts' in fixed:fixed['counts']['teams_linked']=sum(bool(t.get('canonical')) for t in fixed['teams'].values())
    fixed['history_id_repair']=audit
    return fixed,audit


def history_team_ids(source_ids,mappings):
    if any(mappings.get(i,{}).get('conflict') for i in source_ids):return None
    return [mappings.get(i,{}).get('canonical') or i for i in source_ids]


def apply_availability(record, mode, series_ended_at):
    """Research assumption is opt-in. Never backdate observed publication time.

    Use the matched series' actual end, conservatively later than any map end.
    Unknown completion is excluded from research history and fit labels.
    """
    if mode not in SCHEMAS:
        raise ValueError('Unknown availability mode')
    result={**record,'availability_mode':mode,
            'observed_available_at':record['available_at'],
            'availability_assumption':None,'historical_series_end':series_ended_at}
    if mode=='historical-backtest':
        if series_ended_at and instant(series_ended_at)<=instant(record['start']):
            raise ValueError('Series end must follow start')
        result.update(ended_at=series_ended_at,available_at=series_ended_at,
                      availability_assumption='available_after_series_end')
    return result


def read_tables(path, tables):
    with sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True,timeout=1) as c:
        c.row_factory=sqlite3.Row
        c.execute('begin')
        return {t:[dict(r) for r in c.execute('select * from '+t)] for t in tables}


def map_record(series, m, qc, blob):
    if str(m['series_id'])!=str(series['id']):
        raise ValueError('Wrong parent series')
    if not qc.get('event_qc_passed') or not qc.get('lossless_roundtrip'):
        raise ValueError('QC not passed')
    if qc.get('raw_sha256')!=blob['sha256']:
        raise ValueError('Raw/QC hash mismatch')
    names=defaultdict(set)
    for p in m.get('metadata',{}).get('metadata',{}).get('playerTeams',[]):
        if p.get('teamName') and p.get('teamHltvTeamId'):
            names[name_key(p['teamName'])].add('hltv:team:'+str(p['teamHltvTeamId']))
    ids=[]
    for name in (series['team1'],series['team2']):
        if len(names[name_key(name)])!=1:
            raise ValueError('Missing/conflicting team identity')
        ids.append(next(iter(names[name_key(name)])))
    score=qc.get('source_score',{})
    if len(set(ids))!=2 or set(score)!=set(ids) or sum(score.values())!=qc['rounds'] or score[ids[0]]==score[ids[1]]:
        raise ValueError('Invalid canonical round score')
    y=int(score[ids[0]]>score[ids[1]])
    if name_key(m.get('winner') or '')!=name_key(series['team1'] if y else series['team2']):
        raise ValueError('Source map winner disagrees with raw round winner')
    start=datetime.fromtimestamp(series['matchTime'],timezone.utc).isoformat()
    available=max(filter(None,(m.get('parsed_at'),m.get('downloaded_at'),m.get('first_observed_at'))),default=None)
    # No guessed historical end timestamp. Observation is a conservative upper bound.
    return dict(id=m['id'],series_id='rlin:'+str(series['id']),start=start,
                team_a=ids[0],team_b=ids[1],team_a_name=series['team1'],team_b_name=series['team2'],
                map_name=m['mapName'],map_index=m['mapNumber'],best_of=series['bestOf'],
                team_a_win=y,round_score=score,ended_at=available,available_at=available,
                qc_passed=True,events=dict(map_id=m['id'],raw_path=blob['path'],raw_sha256=blob['sha256'],
                                          parsed_path=qc['parsed_path'],rounds=qc['rounds']))


def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def result_record(s,m,payload,qc,blob,old):
    result=qc['map_result']
    if not result['passed']:raise ValueError(';'.join(result['reasons']))
    from .map_qc import round_aggregates
    ids=result['team_ids']
    return dict(id=m['id'],series_id='rlin:'+str(s['id']),start=datetime.fromtimestamp(s['matchTime'],timezone.utc).isoformat(),
                team_a=ids[0],team_b=ids[1],team_a_name=s['team1'],team_b_name=s['team2'],
                map_name=m['mapName'],map_index=m['mapNumber'],best_of=s['bestOf'],team_a_win=int(result['winner']==ids[0]),
                round_score=result['score'],ended_at=m.get('parsed_at') or blob.get('downloaded_at'),
                available_at=m.get('parsed_at') or blob.get('downloaded_at'),qc_passed=True,label_evidence=result['evidence_type'],
                source_kind='rlin_map',aggregates=round_aggregates(m,payload,qc),
                events=dict(map_id=m['id'],raw_path=blob['path'],raw_sha256=blob['sha256'],parsed_path=old.get('parsed_path'),rounds=len(payload['rounds'])))


def enrich_player_history(data,staging,processing):
    """Reuse saved metrics, never reparse raw or invent target rosters as inputs."""
    from .map_qc import player_aggregates
    maps={r['id']:json.loads(r['body']) for r in read_tables(staging,['source_maps'])['source_maps']}
    results=json.loads(Path(processing).read_text(encoding='utf-8'))
    enrichment={}
    for row in data['records']:
        r=results.get(row['id'],{})
        if not r.get('event_qc_passed') or not r.get('metrics_path'):continue
        try:
            metrics=json.loads(Path(r['metrics_path']).read_text(encoding='utf-8'))
        except (OSError,ValueError):continue
        enrichment[row['id']]=player_aggregates(metrics,maps[row['id']].get('metadata',{}).get('metadata',{}).get('playerTeams',[]))
    for row in [*data['records'],*data['history']]:
        for team,values in enrichment.get(row['id'],{}).items():row.setdefault('aggregates',{}).setdefault(team,{}).update(values)
    return data


def load_sources(staging, pandascore, processing, verify_raw=True, availability_mode='strict', label_qc='full-event'):
    if availability_mode not in SCHEMAS:
        raise ValueError('Unknown availability mode')
    st=read_tables(staging,['source_series','source_maps','source_tournaments','blobs'])
    st={t:[json.loads(r['body']) for r in rows] for t,rows in st.items()}
    ps=read_tables(pandascore,['raw_matches'])['raw_matches']
    events={str(e['eventId']):e['eventName'] for e in st['source_tournaments']}
    series={str(s['id']):s for s in st['source_series']}
    raw={}
    for r in sorted(ps,key=lambda r:r['id']):
        if r['source_key'].startswith('pandascore:'):
            raw[r['source_key']]={**json.loads(r['payload']),'received_at':r['received_at']}
    panda=[]
    for key,p in raw.items():
        names=[o['opponent']['name'] for o in p.get('opponents',[]) if o.get('opponent')]
        if p.get('status')!='finished' or len(names)!=2:continue
        panda.append(dict(id=key,teams=names,event=((p['league'].get('name') or '')+' '+(p['serie'].get('full_name') or '')).strip(),
                          stage=p['tournament'].get('name',''),start=p.get('scheduled_at') or p['begin_at']))
    rlin=[dict(id=s['id'],teams=[s['team1'],s['team2']],event=events[s['tournament_id']],
               stage=s.get('stage',''),start=datetime.fromtimestamp(s['matchTime'],timezone.utc).isoformat()) for s in series.values()]
    links=join_series(rlin,panda)
    series_ends={l['rlin_id']:raw[l['pandascore_id']].get('end_at') for l in links if l['status']=='matched'}
    blobs={b['id']:b for b in st['blobs']}
    # Atomic JSON export from the existing processor; no checkpoint writer opened.
    results=json.loads(Path(processing).read_text(encoding='utf-8'))
    good_raw,bad_raw=[],[]
    for key,b in blobs.items():
        try:
            good=not verify_raw or sha_file(b['path'])==b['sha256']
        except OSError:good=False
        (good_raw if good else bad_raw).append(key)
    records=[];exclusions=Counter();assessments=[]
    for m in st['source_maps']:
        try:
            if m['id'] not in good_raw:raise ValueError('Raw missing/corrupt')
            s=series[str(m['series_id'])];old=results.get(m['id'],{});blob=blobs[m['id']]
            if label_qc=='map-result':
                from demo_ingestion.rlin import decode_payload
                from .map_qc import assess_map,research_availability,round_aggregates
                payload=decode_payload(Path(blob['path']).read_bytes())
                qc=assess_map(s,m,payload,old);assessments.append(qc)
                if not qc['map_result']['passed']:raise ValueError(';'.join(qc['map_result']['reasons']))
                row=result_record(s,m,payload,qc,blob,old)
                if old.get('event_qc_passed') and old.get('metrics_path'):
                    try:metrics=json.loads(Path(old['metrics_path']).read_text(encoding='utf-8'))
                    except (OSError,ValueError):metrics={}
                    for team,values in metrics.get('teams',{}).items():
                        for key in ('adr','opening','trade'):
                            metric=values.get(key,{})
                            if metric.get('value') is not None and metric.get('n',0)>0 and metric.get('missing_fraction',0)==0:
                                row['aggregates'].setdefault(team,{})[key]={'value':metric['value'],'n':metric['n']}
                row=(research_availability(row,payload,series_ends.get(str(s['id']))) if availability_mode=='historical-backtest'
                     else apply_availability(row,availability_mode,series_ends.get(str(s['id']))))
                records.append(row);del payload
            else:
                row=map_record(s,m,old,blob)
                records.append(apply_availability(row,availability_mode,series_ends.get(str(m['series_id']))))
        except (ValueError,KeyError) as exc:exclusions[str(exc)]+=1
    # Team mappings are induced only by unambiguous series, with conflicts quarantined.
    suggestions=defaultdict(set);team_evidence=defaultdict(list)
    for link in links:
        if link['status']!='matched':continue
        p=raw[link['pandascore_id']]
        s=series[link['rlin_id']]
        players=[p for m in st['source_maps'] if str(m['series_id'])==str(s['id']) for p in m.get('metadata',{}).get('metadata',{}).get('playerTeams',[])]
        for o in p['opponents']:
            o=o['opponent'];key='pandascore:'+str(o['id'])
            ids={'hltv:team:'+str(v['teamHltvTeamId']) for v in players if v.get('teamHltvTeamId') and name_key(v.get('teamName',''))==name_key(o['name'])}
            suggestions[key].update(ids)
            team_evidence[key].append(dict(rlin_series=s['id'],pandascore_match=link['pandascore_id'],name=o['name']))
    teams={key:dict(canonical=next(iter(ids)) if len(ids)==1 else None,conflict=len(ids)>1,
                    source_ids=sorted(ids),evidence=team_evidence[key]) for key,ids in suggestions.items()}
    history=list(records)
    for key,p in raw.items():
        if p.get('status')!='finished' or not p.get('end_at') or not p.get('winner_id'):continue
        ids=['pandascore:'+str(o['opponent']['id']) for o in p.get('opponents',[])]
        if len(ids)!=2:continue
        canonical=history_team_ids(ids,teams)
        if canonical is None:continue
        if label_qc=='full-event' and not all(teams.get(i,{}).get('canonical') for i in ids):continue
        row=dict(id=key,series_id=('rlin:'+next(l['rlin_id'] for l in links if l['pandascore_id']==key)) if any(l['pandascore_id']==key for l in links) else key,
                            source_kind='pandascore',team_a=canonical[0],team_b=canonical[1],
                            team_a_win=int(ids[0]=='pandascore:'+str(p['winner_id'])),map_name=None,
                            ended_at=p['end_at'],available_at=p['received_at'],start=p['begin_at'])
        history.append(apply_availability(row,availability_mode,p['end_at']))
    # Baseline strength uses one series result OR its map results, never both.
    linked_ids={l['pandascore_id']:'rlin:'+l['rlin_id'] for l in links if l['status']=='matched'}
    represented={r['series_id'] for r in records}
    if label_qc=='full-event':history=[h for h in history if h['id'] not in linked_ids or linked_ids[h['id']] not in represented]
    future=[]
    for key,p in raw.items():
        if p.get('status')!='not_started':continue
        ops=[o['opponent'] for o in p.get('opponents',[])]
        if len(ops)!=2:continue
        ids=['pandascore:'+str(o['id']) for o in ops]
        future.append(dict(id=key,series_id=key,start=p.get('scheduled_at') or p.get('begin_at'),
                           team_a=teams.get(ids[0],{}).get('canonical') or ids[0],team_b=teams.get(ids[1],{}).get('canonical') or ids[1],
                           team_a_name=ops[0]['name'],team_b_name=ops[1]['name'],best_of=p.get('number_of_games'),
                           tournament=p.get('tournament',{}).get('name'),event=p.get('league',{}).get('name')))
    catalog=[dict(id='rlin:'+s['id'],rlin_series_id=s['id'],pandascore_match_id=next((l['pandascore_id'] for l in links if l['rlin_id']==s['id']),None),
                  teams=[s['team1'],s['team2']],event=events[s['tournament_id']],start=datetime.fromtimestamp(s['matchTime'],timezone.utc).isoformat(),
                  best_of=s['bestOf'],winner=s.get('winner'),score=s.get('score'),
                  map_ids=[m['id'] for m in st['source_maps'] if str(m['series_id'])==s['id']]) for s in series.values()]
    data=dict(records=records,history=history,series=catalog,links=links,teams=teams,fixtures=future,
                availability_mode=availability_mode,label_qc=label_qc,qc_assessments=assessments,
                map_catalog=[dict(id=m['id'],series_id='rlin:'+str(m['series_id']),map_name=m['mapName'],map_index=m['mapNumber'],
                                  qc_passed=results.get(m['id'],{}).get('event_qc_passed',False),raw=blobs.get(m['id']),
                                  parsed_path=results.get(m['id'],{}).get('parsed_path')) for m in st['source_maps']],
                counts=dict(series=len(series),maps=len(st['source_maps']),downloaded=len(blobs),raw_verified=len(good_raw) if verify_raw else None,
                            raw_bad=bad_raw,processed=len(results),qc_passed=sum(r.get('event_qc_passed') is True for r in results.values()),
                            baseline_maps=len(records),excluded=dict(exclusions),join=dict(Counter(l['status'] for l in links)),
                            teams_linked=sum(bool(t['canonical']) for t in teams.values()),team_conflicts=sum(t['conflict'] for t in teams.values())))
    return repair_confirmed_history(data,raw)[0] if label_qc=='map-result' else data

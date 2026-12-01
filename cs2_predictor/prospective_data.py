"""Capture current locally available inputs without schema changes or API calls."""
import hashlib
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pandas as pd
from .features import build_features
from .ingest import normalize,timestamp
from .quality import aware


def capture_current(path):
    path=Path(path).resolve()
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as conn:
        conn.row_factory=sqlite3.Row
        conn.execute('PRAGMA query_only=ON')
        conn.execute('BEGIN')
        teams={r['id']:dict(r) for r in conn.execute('SELECT id,source_key,name FROM teams')}
        tournaments={r['id']:dict(r) for r in conn.execute("SELECT id,source_key,name,tier FROM tournaments WHERE tier IN ('S','A','B')")}
        matches=[dict(r) for r in conn.execute("SELECT * FROM matches WHERE demo=0 AND status IN ('finished','not_started')") if r['tournament_id'] in tournaments]
        wanted={m['source_key'] for m in matches}
        latest={}
        for raw in conn.execute('SELECT source_key,payload_hash,payload,received_at FROM raw_matches ORDER BY id DESC'):
            key=raw['source_key']
            if key in wanted and key not in latest:
                latest[key]=dict(raw)
    available_at=pd.Timestamp.now(tz='UTC').isoformat()
    approved,excluded=[],[]
    for m in matches:
        try:
            if aware(m['updated_at'])>aware(available_at):raise ValueError('Future normalized update')
            raw=latest.get(m['source_key'])
            if raw is None:raise ValueError('No observed raw version')
            if aware(raw['received_at'])>aware(available_at):raise ValueError('Future raw availability')
            payload=json.loads(raw['payload'])
            row=normalize(payload,'pandascore' if m['source_key'].startswith('pandascore:') else 'csv')
            stable=lambda tid:teams[tid]['source_key'].split(':')[-1]
            expected=dict(team_a_id=stable(m['team_a']),team_b_id=stable(m['team_b']),
                          winner_id=stable(m['winner']) if m['winner'] is not None else None,
                          start=m['start'],end=m['end'],status=m['status'],best_of=m['best_of'])
            got=dict(team_a_id=str(row['team_a_id']),team_b_id=str(row['team_b_id']),
                     winner_id=str(row['winner_id']) if row.get('winner_id') else None,
                     start=timestamp(row['start']),end=timestamp(row['end']) if row.get('end') else None,
                     status=row['status'],best_of=int(row['best_of']) if row.get('best_of') in (1,3,5,'1','3','5') else None)
            if got!=expected:raise ValueError('Normalized fields differ from latest observed raw version')
            if m['status']=='finished' and (not m['end'] or m['winner'] not in (m['team_a'],m['team_b'])):
                raise ValueError('Incomplete historical result')
            if m['end'] and aware(m['end'])<aware(m['start']):raise ValueError('End before start')
            m['raw_payload_hash'],m['raw_received_at']=raw['payload_hash'],raw['received_at']
            approved.append(m)
        except (KeyError,ValueError,TypeError) as exc:
            excluded.append(dict(id=m['id'],source_key=m['source_key'],reason=str(exc)))
    unchanged=digest==hashlib.sha256(path.read_bytes()).hexdigest()
    if not unchanged:raise RuntimeError('Source database changed during capture; retry a new capture, never alter the old snapshot')
    return dict(schema='prospective-source-v1',available_at=available_at,database_sha256=digest,
                teams=list(teams.values()),matches=approved,excluded=excluded,
                tier_observations=[dict(**t,observed_at=available_at,available_at=available_at,
                    provenance='Current normalized tier observed locally at capture; no historical backfill') for t in tournaments.values()])


def frame_at(snapshot,target,as_of):
    at=aware(as_of)
    if aware(snapshot['available_at'])>=at:raise ValueError('Source not available before prediction')
    if aware(target['start'])<=at or target['status']!='not_started' or target['winner'] is not None or target['end'] is not None:
        raise ValueError('Target is not an unresolved future match')
    eligible_tiers={r['id'] for r in snapshot['tier_observations'] if r['tier'] in ('S','A','B') and aware(r['available_at'])<at}
    history=[SimpleNamespace(**m) for m in snapshot['matches'] if m['tournament_id'] in eligible_tiers
             and m['status']=='finished' and m['end'] and aware(m['end'])<at
             and aware(m['raw_received_at'])<at and aware(m['updated_at'])<at]
    if target['tournament_id'] not in eligible_tiers:raise ValueError('Target tier unavailable at forecast')
    return build_features(history,[SimpleNamespace(**target)])

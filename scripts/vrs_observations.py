"""Bounded observed snapshots; no historical backfill or paid source access."""
import hashlib
from pathlib import Path
import pandas as pd
import requests

from cs2_predictor.quality import aware
from cs2_predictor.prospective import ImmutableJournal
from cs2_predictor.maps import name_key
from demo_ingestion.rlin import atomic_json
from scripts.player_strength_data import parse_vrs
from scripts.run_map_native_missing import read


def monthly_source(at):
    now=pd.Timestamp(aware(at));first=now.normalize().replace(day=1)
    monday=first+pd.Timedelta(days=(7-first.weekday())%7)
    if monday>now:
        first=(first-pd.Timedelta(days=1)).replace(day=1)
        monday=first+pd.Timedelta(days=(7-first.weekday())%7)
    day=monday.strftime('%Y_%m_%d')
    return dict(nominal_date=monday.strftime('%Y-%m-%d'),url='https://raw.githubusercontent.com/ValveSoftware/counter-strike_regional_standings/main/invitation/'+str(monday.year)+'/standings_global_'+day+'.md')


def capture_vrs(root, aliases, *, clock, fetch, max_requests=64, max_bytes=300000):
    root=Path(root);now=aware(clock());statepath=root/'vrs_network_state.json'
    state=read(statepath) if statepath.exists() else dict(calls=0)
    if state.get('blocked'):return dict(status='blocked',calls=state['calls'])
    if state['calls']>=max_requests:return dict(status='budget_exhausted',calls=state['calls'])
    if state.get('last_attempt_at') and (now-aware(state['last_attempt_at'])).total_seconds()<86400:
        return dict(status='not_due',calls=state['calls'])
    root.mkdir(parents=True,exist_ok=True)
    source=monthly_source(now);state.update(calls=state['calls']+1,last_attempt_at=now.isoformat())
    atomic_json(statepath,state)
    response=None;body=bytearray();result={**source,'attempted_at':now.isoformat(),'calls':state['calls']}
    try:
        response=fetch(source['url']);result['http_status']=response.status_code
        if response.status_code in (401,403,429):
            state['blocked']=True;atomic_json(statepath,state);result['status']='blocked'
        elif response.status_code!=200:result['status']='http_'+str(response.status_code)
        else:
            for chunk in response.iter_content(65536):
                body.extend(chunk)
                if len(body)>max_bytes:raise ValueError('VRS response byte limit exceeded')
            captured=aware(clock()).isoformat();snapshot=parse_vrs(bytes(body).decode('utf-8'),source['nominal_date'],captured,aliases)
            digest=hashlib.sha256(body).hexdigest();rawpath=root/'vrs_raw'/(digest+'.md');rawpath.parent.mkdir(exist_ok=True)
            if rawpath.exists():
                if hashlib.sha256(rawpath.read_bytes()).hexdigest()!=digest:raise ValueError('Raw observation checksum mismatch')
            else:
                with rawpath.open('xb') as out:out.write(body)
            key='vrs:'+captured+':'+digest
            journal=ImmutableJournal(root/'vrs_snapshots')
            journal.put(key,dict(snapshot=snapshot,source=source['url'],raw_sha256=digest,raw_path=str(rawpath)))
            rosters=ImmutableJournal(root/'roster_observations')
            rosters.put(key,dict(source='Valve ranked core',captured_at=captured,nominal_date=source['nominal_date'],
                confirmed_match_lineup=False,roles_available=False,teams=snapshot['teams'],raw_sha256=digest))
            result.update(status='captured',captured_at=captured,bytes=len(body),sha256=digest,known_teams=len(snapshot['teams']))
    except requests.RequestException as exc:
        result.update(status='network_error',error=type(exc).__name__)
    except (ValueError,UnicodeError) as exc:
        result.update(status='invalid_response',error=str(exc))
    finally:
        if response is not None:response.close()
    receipts=ImmutableJournal(root/'data_receipts');receipts.put('vrs:'+now.isoformat(),result)
    return result

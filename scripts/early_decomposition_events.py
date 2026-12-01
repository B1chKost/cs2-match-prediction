"""Read-only opening-kill pilot for previously QC-accepted rlin maps."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

import msgpack
import pandas as pd
import pyarrow.parquet as pq

from scripts.early_decomposition import run
from scripts.train_live_map_score import BUNDLE, ROOT, STAGING, score_path, sha


def opening(kills, deaths, sides, freeze_tick, end_tick):
    """Earliest unambiguous enemy kill, cross-checked against the death stream."""
    if not kills or not deaths:
        raise ValueError('no opening')
    tick = min(k['tick'] for k in kills)
    first = [k for k in kills if k['tick'] == tick]
    first_deaths = [d for d in deaths if d['tick'] <= tick]
    if len(first) != 1 or len(first_deaths) != 1 or not freeze_tick < tick < end_tick:
        raise ValueError('ambiguous opening time')
    kill, death = first[0], first_deaths[0]
    attacker, victim = sides.get(kill['killer_steamid']), sides.get(kill['victim_steamid'])
    if (death['tick'] != tick or death['steamid'] != kill['victim_steamid']
            or {attacker, victim} != {2, 3}):
        raise ValueError('opening identity mismatch')
    labels = {2: {'T', 'TERRORIST'}, 3: {'CT'}}
    if any(kill.get(field) is not None and kill[field] not in labels[side]
           for field, side in [('killer_team', attacker), ('victim_team', victim)]):
        raise ValueError('opening side disagreement')
    return int(attacker == 3), tick-freeze_tick


def checkpoint_groups(directory, manifest):
    groups = {}
    for key in ('start_players', 'kill_feed', 'deaths', 'freeze_end_tick', 'round_end_tick', 'winner_team_num'):
        name = manifest['groups'][key]
        if sha(directory/name) != manifest['files'][name]:
            raise ValueError('event file digest mismatch')
        parts = pq.read_table(directory/name, filters=[('round_index','in',[3,6])]).to_pylist()
        if sorted(row['round_index'] for row in parts) != [3,6]:
            raise ValueError('missing checkpoint index')
        groups[key] = {r['round_index']:msgpack.unpackb(r['value'], raw=False) for r in parts}
    return groups


def event_rows():
    data = json.loads(BUNDLE.read_text(encoding='utf8'))
    qc = {row['map_id']:row for row in data['qc_assessments']}
    catalog = {row['id']:row for row in data['map_catalog']}
    rows, excluded = [], Counter()
    with sqlite3.connect(STAGING.as_uri()+'?mode=ro', uri=True) as conn:
        for r in data['records']:
            mid = r['id']
            if not r['qc_passed'] or not all(qc[mid][k]['passed'] for k in ('map_result','round_stats','full_event')):
                excluded['maps: QC'] += 1
                continue
            try:
                path = score_path(r, catalog[mid], conn)
                directory = ROOT/catalog[mid]['parsed_path']
                groups = checkpoint_groups(directory, json.loads((directory/'manifest.json').read_text()))
                body = conn.execute('SELECT body FROM source_maps WHERE id=?', (mid,)).fetchone()
                roster = json.loads(body[0])['metadata']['metadata']['playerTeams']
                owners = {player['steamid']:'hltv:team:'+str(player['teamHltvTeamId']) for player in roster}
            except (ValueError, KeyError, FileNotFoundError) as exc:
                excluded['maps: '+str(exc)] += 1
                continue
            for n in (3,6):
                players = groups['start_players'][n]
                sides = {p['steamid']:p.get('team_num') or {'CT':3, 'T':2}.get(p.get('side')) for p in players}
                try:
                    first_ct, elapsed = opening(groups['kill_feed'][n],groups['deaths'][n],sides,
                                                groups['freeze_end_tick'][n],groups['round_end_tick'][n])
                except (ValueError, KeyError) as exc:
                    excluded['states: '+str(exc)] += 1
                    continue
                ct_owners = {owners[steam] for steam, side in sides.items() if side == 3}
                if len(ct_owners) != 1:
                    raise ValueError('Invalid CT ownership after score validation')
                a, b = path[n]
                y = int(r['team_a_win'])
                if ct_owners.pop() != r['team_a']:
                    a, b, y = b, a, 1-y
                rows.append(dict(map_id=mid,series=r['series_id'],date=pd.Timestamp(r['start']),
                                 available=pd.Timestamp(r['available_at']),name=r['map_name'],checkpoint=n,
                                 a=a,b=b,lead=a-b,first_ct=first_ct,elapsed_ticks=elapsed,
                                 round_y=int(groups['winner_team_num'][n] == 3),y=y))
    return pd.DataFrame(rows), dict(excluded)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(*event_rows(),args.output,events=True)

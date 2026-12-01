"""Descriptive, score-stratified analysis at the end of six completed rounds."""
import json
import sqlite3

import msgpack
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.train_live_map_score import BUNDLE, ROOT, STAGING, score_path, sha


def observations():
    archive = json.loads(BUNDLE.read_bytes())
    training = pd.read_csv(ROOT/'reports/early_decomposition_v1/opening/train_ids.csv')
    ids = set(training.loc[training.checkpoint == 6, 'map_id'])
    qc = {r['map_id']: r for r in archive['qc_assessments']}
    catalog = {r['id']: r for r in archive['map_catalog']}
    rows = []
    with sqlite3.connect(STAGING.as_uri()+'?mode=ro', uri=True) as conn:
        for r in archive['records']:
            mid = r['id']
            if mid not in ids:
                continue
            if not r['qc_passed'] or not all(qc[mid][k]['passed'] for k in ('map_result','round_stats','full_event')):
                raise ValueError(f'QC changed for {mid}')
            path = score_path(r, catalog[mid], conn)
            directory = ROOT/catalog[mid]['parsed_path']
            manifest = json.loads((directory/'manifest.json').read_bytes())
            body, = conn.execute('SELECT body FROM source_maps WHERE id=?', (mid,)).fetchone()
            roster = json.loads(body)['metadata']['metadata']['playerTeams']
            sign = {p['steamid']: 1 if 'hltv:team:'+str(p['teamHltvTeamId']) == r['team_a'] else -1 for p in roster}
            def rounds(key):
                name = manifest['groups'][key]
                if sha(directory/name) != manifest['files'][name]:
                    raise ValueError(f'Invalid digest for {mid} {key}')
                parts = pq.read_table(directory/name, filters=[('round_index','<',6)]).to_pylist()
                if [p['round_index'] for p in parts] != list(range(6)):
                    raise ValueError(f'Incomplete checkpoint for {mid}')
                return [msgpack.unpackb(p['value'], raw=False) for p in parts]
            ct = next(p for p in rounds('start_players')[-1] if p.get('team_num') == 3 or p.get('side') == 'CT')
            orientation = sign[ct['steamid']]
            kills = assists = damage = 0
            for events in rounds('kill_feed'):
                for e in events:
                    attacker = sign.get(e['killer_steamid'])
                    if attacker and attacker != sign[e['victim_steamid']]:
                        kills += attacker
                        if sign.get(e.get('assister_steamid')) == attacker:
                            assists += attacker
            for events in rounds('damage_events'):
                for e in events:
                    attacker = sign.get(e['attacker_steamid'])
                    if attacker and attacker != sign.get(e['user_steamid']) and e['user_steamid'] in sign:
                        damage += attacker * e['dmg_health']
            a,b = path[6]
            rows.append(dict(series=r['series_id'], lead=orientation*(a-b),
                             y=bool(r['team_a_win']) == (orientation == 1), kills=kills*orientation,
                             assists=assists*orientation, adr=damage*orientation/30))
    return pd.DataFrame(rows)


def compare(rows, field):
    # Compare winning CT teams to losing CT teams at the same score in different series.
    pairs = rows[rows.y].merge(rows[~rows.y], on='lead', suffixes=('_win','_loss'))
    pairs = pairs[pairs.series_win != pairs.series_loss]
    delta = pairs[field+'_win'] - pairs[field+'_loss']
    concordance = (delta > 0).astype(float) + .5*(delta == 0)
    series = sorted(set(rows.series))
    indices = {s:i for i,s in enumerate(series)}
    left, right = (pairs[c].map(indices).to_numpy() for c in ('series_win','series_loss'))
    rng = np.random.default_rng(731)
    samples = []
    for _ in range(2000):
        weights = rng.multinomial(len(series), np.full(len(series), 1/len(series)))
        counts = weights[left]*weights[right]
        if counts.sum():
            samples.append(np.average(concordance, weights=counts))
    return len(pairs), concordance.mean(), np.quantile(samples, [.025,.975])


if __name__ == '__main__':
    rows = observations()
    print(len(rows), 'maps;', rows.series.nunique(), 'series')
    for field in ('kills','assists','adr'):
        print(field, compare(rows, field))

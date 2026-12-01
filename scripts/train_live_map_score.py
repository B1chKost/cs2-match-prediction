"""One aggregate-score fit. Real round paths are used only for checkpoint evaluation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

import msgpack
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar

from scripts.live_map_score import SCHEMA, map_probability, score_state
from scripts.run_baseline_research import ROOT, sha

CUTOFF = pd.Timestamp('2026-09-15T00:00:00Z')
END = pd.Timestamp('2026-10-12T00:00:00Z')
BUNDLE = ROOT / 'reports/map_result_v1/unified/bundle.json'
STAGING = ROOT / 'reports/rlin_180/staging.sqlite'


def fit_strength(scores):
    a, b = np.asarray(scores, dtype=float).T

    def nll(q):
        x = a*np.log(q) + b*np.log1p(-q)
        y = b*np.log(q) + a*np.log1p(-q)
        # Number of legal paths to this terminal score is independent of q.
        return -np.sum(np.logaddexp(x, y) - np.log(2))

    fit = minimize_scalar(nll, bounds=(.5, .95), method='bounded')
    if not fit.success:
        raise ValueError('Round strength fit failed')
    return float(fit.x)


def score_path(row, catalog, conn):
    path = ROOT / catalog['parsed_path']
    manifest = json.loads((path / 'manifest.json').read_text())
    if manifest['raw_sha256'] != catalog['raw']['sha256']:
        raise ValueError('Parsed/source digest mismatch')
    body = conn.execute('SELECT body FROM source_maps WHERE id=?', (row['id'],)).fetchone()
    if not body:
        raise ValueError('Missing roster')
    roster = json.loads(body[0])['metadata']['metadata']['playerTeams']
    owner = {p['steamid']: 'hltv:team:'+str(p['teamHltvTeamId']) for p in roster}
    teams = {row['team_a'], row['team_b']}
    if set(owner.values()) != teams or sorted(Counter(owner.values()).values()) != [5, 5]:
        raise ValueError('Invalid roster')

    def column(key):
        name = manifest['groups'][key]
        if sha(path/name) != manifest['files'][name]:
            raise ValueError('Parquet digest mismatch')
        table = pq.read_table(path/name).to_pylist()
        if [r['round_index'] for r in table] != list(range(len(table))):
            raise ValueError('Invalid parquet index')
        return [msgpack.unpackb(r['value'], raw=False) for r in table]

    a = b = 0
    states = [(0, 0)]
    rounds = zip(column('round_number'), column('winner_team_num'), column('start_players'), strict=True)
    for i, (number, winner, players) in enumerate(rounds, start=1):
        if number != i or score_state(a, b)[3] is not None:
            raise ValueError('Invalid round sequence')
        if {p['steamid'] for p in players} != set(owner) or len(players) != 10:
            raise ValueError('Incomplete players')
        sides = {2: [], 3: []}
        for p in players:
            side = p.get('team_num') or {'CT': 3, 'T': 2}.get(p.get('side'))
            if side not in sides:
                raise ValueError('Unknown side')
            sides[side].append(owner[p['steamid']])
        if winner not in sides or any(len(v) != 5 or len(set(v)) != 1 for v in sides.values()):
            raise ValueError('Invalid side mapping')
        won = sides[winner][0] == row['team_a']
        a += int(won)
        b += int(not won)
        states.append((a, b))
    if (a, b) != (row['round_score'][row['team_a']], row['round_score'][row['team_b']]):
        raise ValueError('Replayed score mismatch')
    return states[:-1]


def train(output):
    output.mkdir(parents=True, exist_ok=False)
    data = json.loads(BUNDLE.read_text(encoding='utf-8'))
    qc = {r['map_id']: r for r in data['qc_assessments']}
    catalog = {r['id']: r for r in data['map_catalog']}
    train_rows, valid_rows = [], []
    ids = set()
    for r in data['records']:
        if r['id'] in ids:
            raise ValueError('Duplicate map')
        ids.add(r['id'])
        if not r['qc_passed'] or not qc[r['id']]['map_result']['passed']:
            continue
        start = pd.Timestamp(r['start'])
        if start >= END or not r.get('available_at'):
            continue
        a, b = (r['round_score'][r[side]] for side in ('team_a', 'team_b'))
        if score_state(a, b)[3] != r['team_a_win']:
            raise ValueError('Score/label conflict')
        if start < CUTOFF and pd.Timestamp(r['available_at']) < CUTOFF:
            train_rows.append(r)
        elif CUTOFF <= start < END:
            valid_rows.append(r)
    if {r['series_id'] for r in train_rows} & {r['series_id'] for r in valid_rows}:
        raise ValueError('Series overlaps split')
    strength = fit_strength([(r['round_score'][r['team_a']], r['round_score'][r['team_b']]) for r in train_rows])
    artifact = dict(schema=SCHEMA, strength=strength, cutoff=CUTOFF.isoformat(), source_sha256=sha(BUNDLE),
                    train_maps=len(train_rows), reference_prior=.5, retrospective_availability=True)
    observations, excluded = [], Counter()
    with sqlite3.connect(STAGING.as_uri()+'?mode=ro', uri=True) as conn:
        for r in valid_rows:
            if not qc[r['id']]['round_stats']['passed']:
                excluded['round_stats_qc'] += 1
                continue
            try:
                states = score_path(r, catalog[r['id']], conn)
            except (FileNotFoundError, KeyError, ValueError) as exc:
                excluded[str(exc)] += 1
                continue
            for n in (6, 12, 18, 24):
                if n < len(states):
                    a, b = states[n]
                    observations.append(dict(map_id=r['id'], series=r['series_id'], round=n, a=a, b=b, y=r['team_a_win'],
                                             live=map_probability(a, b, .5, strength),
                                             fair_round=map_probability(a, b, .5, .5)))
    frame = pd.DataFrame(observations)
    if frame.empty:
        raise ValueError(f'No verified live checkpoints: {excluded}')
    metrics = []
    for n, group in frame.groupby('round'):
        result = dict(round=int(n), maps=len(group))
        for model in ('live', 'fair_round'):
            result[model] = float(-np.mean(np.log(np.where(group.y, group[model], 1-group[model]))))
        metrics.append(result)
    report = dict(validation_maps=len(valid_rows), replayed_maps=len(valid_rows)-sum(excluded.values()),
                  exclusions=dict(excluded), validation_end=END.isoformat(), neutral_prior_logloss=float(np.log(2)),
                  checkpoints=metrics, fit_count=1, independent=False)
    for name, value in [('model', artifact), ('evaluation', report),
                        ('split_ids', dict(train=[r['id'] for r in train_rows], evaluation=[r['id'] for r in valid_rows]))]:
        (output / (name+'.json')).write_text(json.dumps(value, indent=2), encoding='utf-8')
    frame.to_csv(output/'checkpoints.csv', index=False)
    print(artifact, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    train(parser.parse_args().output)

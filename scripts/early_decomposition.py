"""Offline, fixed-budget comparison of direct and one-round map forecasts."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scripts.live_map_score import map_probability, score_state

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'reports/data_source_probe_20261119_v1/economy_cache'
KEY = ['map_uid', 'round_num', 'freeze_end_tick']


def branch_average(q, win, lose):
    for value in (q, win, lose):
        if not np.all(np.isfinite(value) & (np.asarray(value) >= 0) & (np.asarray(value) <= 1)):
            raise ValueError('Invalid branch probability')
    return q * win + (1 - q) * lose


def chronological_split(rows, train_end='2026-04-12', eval_start='2026-04-13'):
    group = rows.groupby('series').date
    train = group.transform('max') < pd.Timestamp(train_end, tz='UTC')
    if 'available' in rows:
        train &= rows.groupby('series').available.transform('max') < pd.Timestamp(train_end, tz='UTC')
    future = group.transform('min') >= pd.Timestamp(eval_start, tz='UTC')
    return rows.loc[train].copy(), rows.loc[future].copy()


def economy_rows(checkpoints=(3, 6)):
    def read(table, cols):
        return pd.read_parquet(CACHE / f'75c46426_{table}.parquet', columns=cols)

    maps = read('maps', ['map_uid', 'match_id', 'map_name', 'match_date', 'map_winner_roster_uid',
                         'map_index', 'qc_status', 'structural_qc_pass', 'analysis_eligible_v1'])
    maps = maps[maps.analysis_eligible_v1 & maps.structural_qc_pass & maps.qc_status.eq('pass')]
    rounds = read('rounds', KEY + ['winner_side', 'end_tick', 'start_tick'])
    players = read('player_round_economy', KEY + ['side', 'roster_uid', 'steamid', 'current_equip_value',
                                                  'balance', 'player_active_at_freeze_end'])
    players = players[players.player_active_at_freeze_end & players.map_uid.isin(maps.map_uid)]
    if players.duplicated(KEY + ['steamid']).any():
        raise ValueError('Duplicate player at freeze end')
    sides = players.groupby(KEY + ['side']).agg(
        roster=('roster_uid', 'first'), rosters=('roster_uid', 'nunique'), n=('steamid', 'count'),
        gear=('current_equip_value', 'sum'), cash=('balance', 'sum'),
        n_gear=('current_equip_value', 'count'), n_cash=('balance', 'count'))
    frame = rounds.merge(maps, on='map_uid', validate='many_to_one')
    for side in ['ct', 't']:
        frame = frame.merge(sides.xs(side, level='side').add_suffix('_'+side), on=KEY,
                            how='left', validate='one_to_one')
    rows, excluded = [], Counter()
    for uid, group in frame.sort_values('round_num').groupby('map_uid'):
        wins = Counter()
        candidates = []
        pair = {group.roster_ct.iloc[0], group.roster_t.iloc[0]}
        try:
            for number, r in enumerate(group.itertuples(), 1):
                a, b = wins[r.roster_ct], wins[r.roster_t]
                if (len(pair) != 2 or {r.roster_ct, r.roster_t} != pair or r.round_num != number
                        or (r.n_ct, r.n_t, r.rosters_ct, r.rosters_t) != (5, 5, 1, 1)
                        or (r.n_gear_ct, r.n_gear_t, r.n_cash_ct, r.n_cash_t) != (5, 5, 5, 5)
                        or not r.start_tick <= r.freeze_end_tick < r.end_tick
                        or r.winner_side not in ('ct', 't') or score_state(a, b)[3] is not None):
                    raise ValueError('inconsistent round or freeze state')
                round_y = int(r.winner_side == 'ct')
                if number - 1 in checkpoints:
                    candidates.append(dict(map_id=uid, series=r.match_id, date=r.match_date, name=r.map_name,
                                           checkpoint=number-1, a=a, b=b, lead=a-b,
                                           gear=r.gear_ct-r.gear_t, cash=r.cash_ct-r.cash_t,
                                           round_y=round_y, y=int(r.map_winner_roster_uid == r.roster_ct)))
                wins[r.roster_ct if round_y else r.roster_t] += 1
            winner = r.map_winner_roster_uid
            if winner not in pair or score_state(wins[winner], sum(wins.values())-wins[winner])[3] != 1:
                raise ValueError('terminal score mismatch')
        except ValueError as exc:
            excluded[str(exc)] += 1
            continue
        rows.extend(candidates)
    return pd.DataFrame(rows), dict(excluded)


def fit_forecasts(train, evaluation, features):
    def fit(rows, target, fields):
        transform = ColumnTransformer([('numeric', StandardScaler(), fields),
                                       ('map', OneHotEncoder(handle_unknown='ignore'), ['name'])])
        return make_pipeline(transform, LogisticRegression(C=1, max_iter=500)).fit(rows, rows[target])

    direct = fit(train, 'y', features)
    round_model = fit(train, 'round_y', features)
    continuation = fit(train, 'y', [*features, 'round_y'])
    q = round_model.predict_proba(evaluation)[:, 1]
    win, lose = [continuation.predict_proba(evaluation.assign(round_y=outcome))[:, 1] for outcome in (1, 0)]
    fixed_win = [map_probability(r.a+1, r.b, .5, .5) for r in evaluation.itertuples()]
    fixed_lose = [map_probability(r.a, r.b+1, .5, .5) for r in evaluation.itertuples()]
    return dict(direct=direct.predict_proba(evaluation)[:, 1], round_q=q,
                factor=branch_average(q, win, lose),
                fixed=branch_average(q, np.array(fixed_win), np.array(fixed_lose)))


def summarize(frame, names):
    result = {}
    losses = {}
    weights = 1/frame.groupby('series').y.transform('size').to_numpy()
    for name in names:
        p = frame[name].to_numpy()
        y = frame.y.to_numpy()
        ll = -np.log(np.clip(np.where(y, p, 1-p), 1e-15, 1))
        br = (y-p)**2
        losses[name] = pd.DataFrame({'ll':ll, 'brier':br, 'series':frame.series}).groupby('series').mean()
        bins = []
        for k in range(5):
            mask = (np.minimum((p*5).astype(int), 4) == k)
            if mask.any():
                bins.append(dict(bin=k, rows=int(mask.sum()), series=int(frame.series[mask].nunique()),
                                 p=float(np.average(p[mask],weights=weights[mask])),
                                 observed=float(np.average(y[mask],weights=weights[mask]))))
        result[name] = dict(**losses[name].mean().to_dict(), calibration=bins,
                            mean_p=float(np.average(p,weights=weights)), frequency=float(np.average(y,weights=weights)))
    comparisons = [('factor','direct'), ('fixed','direct'), ('direct','score'), ('factor','score')]
    if 'before_direct' in names:
        comparisons += [('direct','before_direct'), ('factor','before_factor')]
    rng = np.random.default_rng(4107)
    resample = rng.integers(0, frame.series.nunique(), (5000, frame.series.nunique()))
    for left, right in comparisons:
        delta = (losses[left]-losses[right]).to_numpy()
        limits = np.quantile(delta[resample].mean(axis=1), [.025,.975],axis=0)
        result[left+' minus '+right] = {key:[float(delta[:,i].mean()), *limits[:,i].tolist()]
                                        for i,key in enumerate(['ll','brier'])}
    return result


def run(rows, excluded, output, events):
    if rows.duplicated(['map_id','checkpoint']).any() or not (rows.a+rows.b == rows.checkpoint).all():
        raise ValueError('Invalid early checkpoints')
    train, evaluation = chronological_split(rows, '2026-10-14', '2026-10-15') if events else chronological_split(rows)
    if set(train.series) & set(evaluation.series) or train.empty or evaluation.empty:
        raise ValueError('Invalid whole-series time split')
    fields = ['checkpoint','lead']
    extra = ['first_ct','elapsed_ticks'] if events else ['gear','cash']
    forecasts = fit_forecasts(train, evaluation, fields+extra)
    if events:
        before = fit_forecasts(train, evaluation, fields)
        forecasts.update(before_direct=before['direct'], before_factor=before['factor'])
    estimates = evaluation.assign(**forecasts)
    estimates['score'] = [map_probability(r.a,r.b,.5,.5) for r in evaluation.itertuples()]
    names = ['score','direct','factor','fixed'] + (['before_direct','before_factor'] if events else [])
    groups = [('pooled',estimates), *estimates.groupby('checkpoint')]
    metrics = {str(k):dict(rows=len(g),series=g.series.nunique(),maps=g.map_id.nunique(),
                           metrics=summarize(g,names)) for k,g in groups}
    output.mkdir(parents=True,exist_ok=False)
    train[['date','series','map_id','checkpoint']].to_csv(output/'train_ids.csv',index=False)
    estimates.to_csv(output/'predictions.csv',index=False)
    report = dict(train_series=train.series.nunique(), train_maps=train.map_id.nunique(),
                  train_rows=len(train),excluded=excluded,embargo_rows=len(rows)-len(train)-len(evaluation),
                  fits=6 if events else 3, independent=False, results=metrics)
    (output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(output, report['train_rows'], metrics['pooled']['rows'], metrics['pooled']['metrics']['factor minus direct'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(*economy_rows(), args.output, events=False)

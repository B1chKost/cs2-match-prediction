"""Fixed-budget map-outcome ablation on team freeze-end inventory summaries."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from scripts.early_decomposition import CACHE, chronological_split
from scripts.live_buy_sequence import CHECKPOINTS, metrics, power, prepare
from scripts.live_map_score import map_probability

GRENADES = {'Smoke Grenade': 'smoke', 'Flashbang': 'flash', 'Molotov': 'fire',
            'Incendiary Grenade': 'fire', 'High Explosive Grenade': 'he', 'Decoy Grenade': 'decoy'}
WEAPONS = [f'w{i}' for i in range(1, 6)]
UTILITY = ['smoke', 'flash', 'fire', 'he', 'decoy']
BASE = ['gear', 'cash', *WEAPONS]
FULL = [*BASE, *UTILITY]
VARIANTS = dict(gear_only=['gear'], weapon_mix=WEAPONS, grenades=UTILITY, bank=['cash'],
                gear_weapon_bank=BASE, full=FULL, interactions=[*FULL, 'rifle_flash', 'rifle_smoke'])
PAIRS = [(name, 'score') for name in VARIANTS] + [
    ('gear_weapon_bank', 'gear_only'), ('full', 'gear_weapon_bank'), ('interactions', 'full'),
    ('full', 'gear_only'), ('full', 'ui_weapon_cash')]


def inventory_counts(inventory):
    items = json.loads(inventory)
    counts = Counter(GRENADES[item] for item in items if item in GRENADES)
    tier = power(inventory)
    if tier:
        counts[f'w{tier}'] = 1
    return dict(counts)


def states():
    rows, _ = prepare()
    key = ['map_uid', 'round_num']
    players = pd.read_parquet(CACHE / '75c46426_player_round_economy.parquet', columns=[
        *key, 'side', 'inventory_json', 'player_active_at_freeze_end'])
    players = players.loc[players.player_active_at_freeze_end & players.map_uid.isin(rows.map_uid)
                          & players.round_num.isin([i + 1 for i in CHECKPOINTS])]
    records = {s: inventory_counts(s) for s in players.inventory_json.unique()}
    lookup = pd.DataFrame.from_dict(records, orient='index', columns=[*WEAPONS, *UTILITY]).fillna(0)
    totals = players.join(lookup, on='inventory_json').groupby([*key, 'side'])[lookup.columns].sum()
    rifles = totals[['w3', 'w4', 'w5']].sum(axis=1) / 5
    for kind in ['smoke', 'flash']:
        totals['rifle_' + kind] = rifles * totals[kind]
    delta = totals.xs('ct', level='side') - totals.xs('t', level='side')
    rows = rows.merge(delta, on=key, how='left', validate='one_to_one')
    if rows[VARIANTS['interactions']].isna().any().any():
        raise ValueError('Incomplete team inventories')
    p = np.array([map_probability(r.a, r.b, .5, .5) for r in rows.itertuples()])
    leverage = np.array([map_probability(r.a+1, r.b, .5, .5) - map_probability(r.a, r.b+1, .5, .5)
                         for r in rows.itertuples()])
    return rows.assign(score=p, offset=logit(p), leverage=leverage/(p*(1-p)))


def fit_predict(train, evaluation, fields):
    x = train[fields].to_numpy(dtype=float)
    weights = 1 / train.groupby('series').y.transform('size').to_numpy()
    weights *= len(train) / weights.sum()
    scale = np.sqrt(np.average(x**2, axis=0, weights=weights))
    scale[scale == 0] = 1
    x = (x / scale) * train.leverage.to_numpy()[:, None]
    offset, y = train.offset.to_numpy(), train.y.to_numpy()

    def objective(beta):
        z = offset + x @ beta
        loss = weights @ (np.logaddexp(0, z) - y*z) + .5 * (beta @ beta)
        gradient = x.T @ (weights * (expit(z)-y)) + beta
        return loss, gradient

    fitted = minimize(objective, np.zeros(len(fields)), method='L-BFGS-B', jac=True,
                      options={'maxiter': 500, 'ftol': 1e-12})
    if not fitted.success:
        raise ValueError(fitted.message)
    correction = (evaluation[fields].to_numpy()/scale) @ fitted.x
    return expit(evaluation.offset + evaluation.leverage * correction)


def run(output):
    from scripts.live_buy_sequence import sequence_probability

    rows = states()
    blocks = []
    report = {}
    for start, end in [('2026-03-30', '2026-04-06'), ('2026-04-06', '2026-04-12'),
                       ('2026-04-13', '2026-04-21')]:
        train, evaluation = chronological_split(rows, str((pd.Timestamp(start)-pd.Timedelta(days=1)).date()), start)
        evaluation = evaluation[evaluation.groupby('series').date.transform('max') < pd.Timestamp(end, tz='UTC')]
        if evaluation.empty or train.empty or set(evaluation.series) & set(train.series):
            raise ValueError('Invalid temporal split')
        estimates = evaluation[['series', 'map_id', 'date', 'checkpoint', 'y', 'score']].copy()
        cash = .5 + .10 * np.tanh(evaluation.cash/10000)
        weapon = .5 + .30 * np.tanh((evaluation.strength_ct-evaluation.strength_t)/10)
        estimates['ui_weapon_cash'] = [sequence_probability(a, b, w, c, c)
                                       for a, b, w, c in zip(evaluation.a, evaluation.b, weapon, cash)]
        for variant, fields in VARIANTS.items():
            estimates[variant] = fit_predict(train, evaluation, fields)
        methods = ['score', 'ui_weapon_cash', *VARIANTS]
        report[start] = dict(train_series=train.series.nunique(), **metrics(estimates, methods, PAIRS))
        blocks.append(estimates.assign(block=start))
    early = pd.concat(blocks[:2])
    report['early'] = metrics(early, methods, PAIRS)
    all_predictions = pd.concat(blocks)
    if all_predictions.groupby('series').block.nunique().max() != 1:
        raise ValueError('Overlapping evaluation series')
    output.mkdir(parents=True, exist_ok=False)
    all_predictions.to_csv(output/'predictions.csv', index=False)
    (output/'metrics.json').write_text(json.dumps(report, allow_nan=False, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)

"""Offline map-winner study from freeze-end inventories, with a fixed two-round horizon."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from math import tanh
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.early_decomposition import CACHE, chronological_split, economy_rows
from scripts.live_map_economy import WEAPON_POWER, equipment_probability
from scripts.live_map_score import map_probability, score_state

CHECKPOINTS = (3, 6, 9, 15, 18, 21)
METHODS = ('score', 'equipment', 'weapon', 'cash', 'weapon_cash', 'buy_one', 'buy_two')


def buy(value):
    return int(value >= 5000) + int(value >= 20000)


@lru_cache(maxsize=65536)
def power(inventory):
    return max((WEAPON_POWER.get(item, 0) for item in json.loads(inventory)), default=0)


def sequence_probability(a, b, q, after_win, after_loss):
    def continuation(x, y, second):
        winner = score_state(x, y)[3]
        if winner is not None:
            return float(winner)
        return (second * map_probability(x + 1, y, .5, .5)
                + (1 - second) * map_probability(x, y + 1, .5, .5))

    return q * continuation(a + 1, b, after_win) + (1 - q) * continuation(a, b + 1, after_loss)


def prepare():
    rows, excluded = economy_rows(CHECKPOINTS)
    key = ['map_uid', 'round_num']
    players = pd.read_parquet(CACHE / '75c46426_player_round_economy.parquet', columns=[
        *key, 'side', 'current_equip_value', 'inventory_json', 'player_active_at_freeze_end'])
    players = players.loc[players.player_active_at_freeze_end &
                          players.round_num.isin([x + 1 for x in CHECKPOINTS]) &
                          players.map_uid.isin(rows.map_id)].copy()
    if players.inventory_json.isna().any():
        raise ValueError('Missing freeze-end inventory')
    players['power'] = players.inventory_json.map(power)
    sides = players.groupby([*key, 'side']).agg(
        value=('current_equip_value', 'sum'), strength=('power', 'sum'), players=('power', 'size')).unstack()
    sides.columns = ['_'.join(col) for col in sides.columns]
    rows = rows.assign(map_uid=rows.map_id, round_num=rows.checkpoint + 1).merge(
        sides, on=key, validate='one_to_one', how='left')
    if not ((rows.value_ct - rows.value_t == rows.gear) & (rows.players_ct == 5) & (rows.players_t == 5)).all():
        raise ValueError('Mismatched freeze-end snapshots')
    rounds = pd.read_parquet(CACHE / '75c46426_rounds.parquet', columns=[*key, 'winner_side'])
    # All checkpoints plus the next round are on the same side of the half.
    following = rounds.assign(round_num=rounds.round_num - 1).rename(columns={'winner_side': 'second_side'})
    rows = rows.merge(following, on=key, how='left', validate='one_to_one')
    for r in rows.itertuples():
        ended = score_state(r.a + r.round_y, r.b + 1 - r.round_y)[3] is not None
        if pd.isna(r.second_side) != ended:
            raise ValueError('Missing or post-terminal second round')
    return rows, excluded


def train_tables(train):
    counts = Counter()
    wins = Counter()
    for r in train.itertuples():
        a, b = buy(r.value_ct), buy(r.value_t)
        for left, right, first, side in [(a, b, r.round_y, 'ct'), (b, a, 1 - r.round_y, 't')]:
            counts[left, right, 'first'] += 1
            wins[left, right, 'first'] += first
            if pd.notna(r.second_side):
                counts[left, right, first] += 1
                wins[left, right, first] += int(r.second_side == side)
    table = []
    chance = {}
    for a in range(3):
        for b in range(3):
            for stage in ('first', 0, 1):
                key = (a, b, stage)
                n = counts[key]
                chance[key] = (wins[key] + 5) / (n + 10)
                table.append(dict(left=a, right=b, stage=stage, oriented_rows=n, wins=wins[key], q=chance[key]))
    return chance, table


def predict(r, chance):
    a, b = r.a, r.b
    w = .5 + .30 * tanh((r.strength_ct - r.strength_t) / 10)
    cash = .5 + .10 * tanh(r.cash / 10000)
    left, right = buy(r.value_ct), buy(r.value_t)
    first = chance[left, right, 'first']
    return dict(score=map_probability(a, b, .5, .5),
                equipment=equipment_probability(a, b, .5, int(r.value_ct), int(r.value_t)),
                weapon=sequence_probability(a, b, w, .5, .5),
                cash=sequence_probability(a, b, .5, cash, cash),
                weapon_cash=sequence_probability(a, b, w, cash, cash),
                buy_one=sequence_probability(a, b, first, .5, .5),
                buy_two=sequence_probability(a, b, first, chance[left, right, 1], chance[left, right, 0]))


def metrics(group, methods=METHODS, pairs=None):
    p = group[list(methods)]
    ll = -np.log(p.where(group.y.astype(bool), 1 - p, axis=0).clip(1e-15, 1))
    brier = p.sub(group.y, axis=0) ** 2
    per = ll.groupby(group.series).mean()
    resample = np.random.default_rng(4107).integers(0, len(per), (5000, len(per)))
    def diff(left, right):
        delta = (per[left] - per[right]).to_numpy()
        return [float(delta.mean()), *np.quantile(delta[resample].mean(axis=1), [.025, .975]).tolist()]
    if pairs is None:
        pairs = [(m, 'score') for m in METHODS[1:]] + [
            ('weapon_cash', 'weapon'), ('buy_two', 'buy_one'), ('buy_two', 'equipment'),
            ('buy_two', 'weapon_cash')]
    return dict(maps=group.map_id.nunique(), series=len(per), rows=len(group),
                log_loss=per.mean().to_dict(), brier=brier.groupby(group.series).mean().mean().to_dict(),
                paired={f'{l}-{r}': diff(l, r) for l, r in pairs})


def main(output):
    rows, excluded = prepare()
    train, future = chronological_split(rows)
    if train.empty or future.empty or set(train.series) & set(future.series):
        raise ValueError('Invalid chronology')
    chance, table = train_tables(train)
    inputs = future[['a', 'b', 'cash', 'value_ct', 'value_t', 'strength_ct', 'strength_t']]
    predicted = pd.DataFrame([predict(r, chance) for r in inputs.itertuples()], index=future.index)
    result = pd.concat([future.rename(columns={'cash': 'cash_difference'}), predicted], axis=1)
    summary = dict(excluded=excluded, train_series=train.series.nunique(), train_maps=train.map_id.nunique(),
                   train_rows=len(train), embargo_rows=len(rows)-len(train)-len(future),
                   pooled=metrics(result), checkpoints={k: metrics(g) for k, g in result.groupby('checkpoint')})
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(table).to_csv(output / 'transition_counts.csv', index=False)
    result.to_csv(output / 'predictions.csv', index=False)
    train[['series','map_id','date','checkpoint']].to_csv(output / 'train_ids.csv', index=False)
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf8')
    print(json.dumps(summary['pooled'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    main(parser.parse_args().output)

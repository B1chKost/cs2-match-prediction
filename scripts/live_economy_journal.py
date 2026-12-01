"""Write and score paired, manually observed freeze-end forecasts."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from math import log
from pathlib import Path
import re

from cs2_predictor.prospective import ImmutableJournal
from cs2_predictor.quality import aware
from scripts.live_map_economy import economy_probability
from scripts.live_map_score import map_probability, score_state

CHECKPOINTS = (6, 12, 18)
SCHEMA = 'live-economy-observation-v1'


def map_key(target, map_name):
    fixture = target['source_key']
    if (not re.fullmatch(r'pandascore:[1-9][0-9]*', fixture) or not re.fullmatch(r'de_[a-z0-9_]+', map_name)
            or target['team_a'] == target['team_b']):
        raise ValueError('Требуется реальный матч, две разные команды и выбранная карта.')
    return f'{fixture}:{map_name}'


class EconomyStudy:
    def __init__(self, root):
        root = Path(root)
        self.points = ImmutableJournal(root / 'checkpoints')
        self.results = ImmutableJournal(root / 'results')

    def read_points(self, key):
        return [self.points.read(path) for n in CHECKPOINTS if (path := self.points.path(f'{key}:{n}')).exists()]

    def record(self, target, map_name, prior_at, prior, score, sides, at, *, names=None):
        key = map_key(target, map_name)
        observed, start, forecast = map(aware, (at, target['start'], prior_at))
        if not forecast < start <= observed:
            raise ValueError('Предматчевый прогноз должен быть сохранён до начала серии.')
        a, b = score
        if score_state(a, b)[3] is not None or a+b not in CHECKPOINTS:
            raise ValueError('Запишите закупку после 6, 12 или 18 завершённых раундов.')
        point_key = f'{key}:{a+b}'
        if self.points.path(point_key).exists() or self.results.path(key).exists():
            raise ValueError('Эта контрольная точка или результат уже записаны.')
        order = [target['team_a'], target['team_b']]
        if names is not None and (len(names) != 2 or any(not isinstance(n, str) or not n for n in names)):
            raise ValueError('Требуются названия обеих команд.')
        payload = dict(schema=SCHEMA, source='manual_freeze_end', map=key, teams=order,
                       observed_at=observed.isoformat(), prior_at=forecast.isoformat(), prior=prior,
                       series_start=start.isoformat(), names=list(names) if names is not None else None,
                       score=[a,b], equipment=[asdict(side) for side in sides],
                       p_score=map_probability(a,b,prior,.5), p_economy=economy_probability(a,b,prior,*sides))
        if not self.valid_sequence([*self.read_points(key), payload]):
            raise ValueError('Контрольные точки должны идти по ходу одной карты с одним предматчевым прогнозом.')
        try:
            self.points.put(point_key, payload)
        except FileExistsError:
            raise ValueError('Эта контрольная точка уже записана.') from None

    def settle(self, target, map_name, score, at):
        key = map_key(target, map_name)
        rows = self.read_points(key)
        winner = score_state(*score)[3]
        observed = aware(at)
        order = [target['team_a'], target['team_b']]
        if not self.valid_sequence(rows):
            raise ValueError('В журнале конфликт контрольных точек этой карты.')
        if winner is None or not rows or any(not self.precedes(row, order, score, observed) for row in rows):
            raise ValueError('Введите итоговый счёт той же карты после записанной контрольной точки.')
        try:
            self.results.put(key, dict(schema=SCHEMA, source='manual_final_score', map=key, teams=order,
                observed_at=observed.isoformat(), score=list(score), y=winner))
        except FileExistsError:
            raise ValueError('Результат этой карты уже записан.') from None

    @staticmethod
    def precedes(row, teams, score, at):
        return (row['teams'] == teams and aware(row['observed_at']) < at
                and all(before <= final for before, final in zip(row['score'], score, strict=True)))

    def valid_sequence(self, rows):
        return all(
            first['prior'] == second['prior'] and first['prior_at'] == second['prior_at']
            and self.precedes(first, second['teams'], second['score'], aware(second['observed_at']))
            for first, second in zip(rows, rows[1:])
        )

    def pending(self):
        maps = {}
        for path in self.points.root.glob('*.json'):
            row = self.points.read(path)
            if not self.results.path(row['map']).exists():
                maps[row['map']] = row
        return maps

    def summary(self):
        games = defaultdict(list)
        for path in self.points.root.glob('*.json'):
            row = self.points.read(path)
            games[row['map']].append(row)
        losses = defaultdict(list)
        pending = conflicts = 0
        for key, rows in games.items():
            rows.sort(key=lambda row: sum(row['score']))
            if not self.valid_sequence(rows):
                conflicts += 1
                continue
            path = self.results.path(key)
            if not path.exists():
                pending += 1
                continue
            result = self.results.read(path)
            final_at = aware(result['observed_at'])
            if any(not self.precedes(row, result['teams'], result['score'], final_at) for row in rows):
                conflicts += 1
                continue
            for row in rows:
                losses[sum(row['score'])].append([
                    -log(max(1e-15, row[p] if result['y'] else 1-row[p])) for p in ('p_score','p_economy')
                ])
        return dict(pending_maps=pending, conflicted_maps=conflicts, by_round=[
            dict(round=n, maps=len(rows), score=sum(x[0] for x in rows)/len(rows),
                 economy=sum(x[1] for x in rows)/len(rows))
            for n, rows in sorted(losses.items())
        ])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--journal', type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(EconomyStudy(args.journal).summary(), indent=2))

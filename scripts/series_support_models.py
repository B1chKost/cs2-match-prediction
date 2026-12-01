"""Separate support-corrected research policy and sequential BO state."""
from collections import Counter

import numpy as np
import pandas as pd

from scripts.series_bo_models import majority_link


def instant(value):
    at = pd.Timestamp(value)
    if pd.isna(at) or at.tzinfo is None:
        raise ValueError('Aware timestamp required')
    return at.tz_convert('UTC')


def support_probability(raw, prior, support_a, support_b):
    values = np.asarray([raw, prior, support_a, support_b], dtype=float)
    if not np.isfinite(values).all() or not 0 <= raw <= 1 or not 0 <= prior <= 1 or min(support_a, support_b) < 0:
        raise ValueError('Invalid probability or fitted support')
    n = min(support_a, support_b)
    weight = n / (n + 10)
    return float(np.clip(weight * raw + (1 - weight) * prior, .01, .99))


def replay_online(frozen, past, updates, targets):
    state = OnlineBoState(frozen, past)
    if not targets or len({r['key'] for r in targets}) != len(targets):
        raise ValueError('Unique, nonempty forecast targets required')
    maximum = max(instant(r['as_of']) for r in targets)
    events = [(instant(r['as_of']), 0, str(r['key']), r) for r in targets]
    # Only event timestamps are inspected for results outside the forecast span.
    events += [(instant(r['end']), 1, str(r['id']), r) for r in updates if instant(r['end']) < maximum]
    snapshots = {}
    for at, kind, _, row in sorted(events, key=lambda e: e[:3]):
        if kind == 1:
            state.update(row)
        else:
            a, b = row['team_a'], row['team_b']
            snapshots[row['key']] = dict(raw=state.predict(a,b,row['best_of'],at), support=state.support(a,b))
    return state, snapshots


class OnlineBoState:
    def __init__(self, frozen, past):
        self.cutoff_ = instant(frozen.cutoff_)
        self.prior_precision = 1 / frozen.C
        if not np.isfinite(self.prior_precision) or self.prior_precision <= 0:
            raise ValueError('Positive finite prior precision required')
        if len(frozen.teams_) != len(frozen.coefficients_) or not np.isfinite(frozen.coefficients_).all():
            raise ValueError('Invalid frozen strengths')
        self.means = dict(zip(frozen.teams_, map(float, frozen.coefficients_)))
        if len(self.means) != len(frozen.teams_) or not past.id.is_unique:
            raise ValueError('Duplicate team or result IDs')
        if set(past.team_a) | set(past.team_b) != set(self.means):
            raise ValueError('Training vocabulary differs from frozen fit')
        self.precisions = {team: self.prior_precision for team in self.means}
        self.counts = Counter()
        self.seen = set(past.id)
        self.last_end = None
        for r in past.to_dict('records'):
            self._validate_row(r)
            if instant(r['end']) >= self.cutoff_:
                raise ValueError('Future training row')
            _, _, curvature = self._likelihood(r['team_a'], r['team_b'], r['best_of'])
            for team in (r['team_a'], r['team_b']):
                self.precisions[team] += curvature
                self.counts[team] += 1
        self.schema_ = 'online-series-support-v1'

    @staticmethod
    def _validate_row(row):
        if row['team_a'] == row['team_b'] or row['y'] not in (0, 1) or row['best_of'] not in (1, 3, 5):
            raise ValueError('Invalid teams, label or BO')
        if instant(row['start']) >= instant(row['end']):
            raise ValueError('Invalid result times')

    def _likelihood(self, a, b, best_of):
        z = self.means.get(a, 0.) - self.means.get(b, 0.)
        q, derivative = majority_link(np.array([z]), np.array([best_of]))
        q, derivative = float(q[0]), float(derivative[0])
        denominator = max(q * (1 - q), 1e-12)
        return q, derivative / denominator, derivative * derivative / denominator

    def predict(self, a, b, best_of, at):
        at = instant(at)
        if a == b or best_of not in (1, 3, 5) or at < self.cutoff_ or (self.last_end is not None and at <= self.last_end):
            raise ValueError('Invalid target or result unavailable strictly before forecast')
        return self._likelihood(a, b, best_of)[0]

    def update(self, row):
        self._validate_row(row)
        end = instant(row['end'])
        if row['id'] in self.seen or end < self.cutoff_ or (self.last_end is not None and end < self.last_end):
            raise ValueError('Duplicate or out-of-order result')
        a, b = row['team_a'], row['team_b']
        q, slope, curvature = self._likelihood(a, b, row['best_of'])
        gradient = (row['y'] - q) * slope
        va, vb = (1 / self.precisions.get(t, self.prior_precision) for t in (a, b))
        denominator = 1 + curvature * (va + vb)
        self.means[a] = self.means.get(a, 0.) + va * gradient / denominator
        self.means[b] = self.means.get(b, 0.) - vb * gradient / denominator
        self.precisions[a] = 1 / (va - va * va * curvature / denominator)
        self.precisions[b] = 1 / (vb - vb * vb * curvature / denominator)
        self.counts.update((a, b))
        self.seen.add(row['id'])
        self.last_end = end

    def support(self, a, b):
        return self.counts[a], self.counts[b]

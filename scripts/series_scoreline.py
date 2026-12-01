"""Offline series-winner experiment using final map counts and dated team ratings."""
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite, log, sqrt

import numpy as np
from scipy.special import expit

from scripts.series_bo_models import majority_link


def utc(value):
    try:
        at = datetime.fromisoformat(value) if isinstance(value, str) else value
        if not isinstance(at, datetime) or at.utcoffset() is None:
            raise ValueError
        return at.astimezone(UTC)
    except (TypeError, ValueError) as exc:
        raise ValueError('invalid_timestamp') from exc


@dataclass(frozen=True)
class Result:
    match_id: int
    team_a: int
    team_b: int
    best_of: int
    start: datetime
    end: datetime
    available: datetime
    wins_a: int
    wins_b: int


def parse_result(raw):
    """Check the named series score against played map winners in their actual order."""
    if (raw.get('status') != 'finished' or raw.get('match_type') != 'best_of'
            or raw.get('forfeit') is not False or raw.get('draw') is not False
            or raw.get('game_advantage') is not None):
        raise ValueError('nonstandard_series')
    mid, bo = raw.get('id'), raw.get('number_of_games')
    opponents = raw.get('opponents') or []
    teams = [(o.get('opponent') or {}).get('id') for o in opponents if o.get('type') == 'Team']
    if (type(mid) is not int or type(bo) is not int or bo not in (1, 3, 5)
            or len(opponents) != 2 or len(teams) != 2 or teams[0] == teams[1]
            or not all(type(t) is int and t > 0 for t in teams)):
        raise ValueError('team_or_format')
    results = raw.get('results') or []
    scores = {r.get('team_id'): r.get('score') for r in results}
    if (len(results) != 2 or set(scores) != set(teams)
            or not all(type(v) is int and v >= 0 for v in scores.values())):
        raise ValueError('invalid_score')
    winner = raw.get('winner_id')
    wins_needed = bo//2 + 1
    if (raw.get('winner_type') != 'Team' or winner not in teams or scores[winner] != wins_needed
            or min(scores.values()) >= wins_needed or (raw.get('winner') or {}).get('id', winner) != winner):
        raise ValueError('winner_score_conflict')
    games = raw.get('games') or []
    if (not games or any(type(g.get('position')) is not int or type(g.get('id')) is not int
                         or g.get('match_id') != mid for g in games)
            or len({g['id'] for g in games}) != len(games)
            or sorted(g['position'] for g in games) != list(range(1, len(games)+1))
            or len(games) > bo):
        raise ValueError('map_sequence')
    counted = Counter()
    for game in sorted(games, key=lambda g: g['position']):
        side = game.get('winner') or {}
        if game['position'] > sum(scores.values()):
            if (game.get('status') not in ('not_played', 'canceled', 'not_started')
                    or side or game.get('end_at') or game.get('forfeit')):
                raise ValueError('contradictory_unplayed_map')
            continue
        if (game.get('status') != 'finished' or game.get('finished') is not True
                or game.get('forfeit') is not False or side.get('type') != 'Team'
                or side.get('id') not in teams or wins_needed in counted.values()):
            raise ValueError('invalid_played_map')
        counted[side['id']] += 1
    if any(counted[t] != scores[t] for t in teams):
        raise ValueError('maps_disagree_with_score')
    start, end, modified = (utc(raw.get(k)) for k in ('begin_at', 'end_at', 'modified_at'))
    if end <= start:
        raise ValueError('invalid_match_times')
    a, b = teams
    map_ends = [utc(g['end_at']) for g in games if g.get('end_at') and g['status'] == 'finished']
    return Result(mid, a, b, bo, start, end, max(end, modified, *map_ends), scores[a], scores[b])


@dataclass(frozen=True)
class Decision:
    match_id: int
    team_a: int
    team_b: int
    best_of: int
    at: datetime


@dataclass(frozen=True)
class Forecast:
    winner: float
    score: float
    support: int
    latest: datetime | None


@dataclass(frozen=True)
class Rating:
    mean: float
    variance: float
    count: int
    at: datetime


_nodes, _weights = np.polynomial.hermite.hermgauss(32)
NORMAL_NODES = sqrt(2) * _nodes
NORMAL_WEIGHTS = _weights / sqrt(np.pi)


class PairFilter:
    def __init__(self, sigma, half_life_days, *, scoreline):
        if not all(isfinite(v) and v > 0 for v in (sigma, half_life_days)):
            raise ValueError('Require positive finite rating parameters')
        self.prior_variance = sigma**2
        self.half_life_seconds = half_life_days*86400
        self.scoreline = scoreline
        self.ratings = {}

    def _rating(self, team, at):
        previous = self.ratings.get(team)
        if previous is None:
            return Rating(0., self.prior_variance, 0, at)
        elapsed = (at - previous.at).total_seconds()
        if elapsed < 0:
            raise ValueError('Rating queried before its last update')
        rho = 2**(-elapsed / self.half_life_seconds)
        variance = rho**2 * previous.variance + (1-rho**2) * self.prior_variance
        return Rating(rho * previous.mean, variance, previous.count, at)

    def _difference(self, a, b, at):
        if a == b:
            raise ValueError('Require distinct teams')
        left, right = self._rating(a, at), self._rating(b, at)
        nodes = left.mean - right.mean + sqrt(left.variance+right.variance) * NORMAL_NODES
        return left, right, nodes

    def probability(self, a, b, best_of, at):
        _, _, nodes = self._difference(a, b, at)
        probabilities, _ = majority_link(nodes, np.full(nodes.shape, best_of))
        return float(NORMAL_WEIGHTS @ probabilities)

    def update(self, result):
        a, b = result.team_a, result.team_b
        left, right, nodes = self._difference(a, b, result.available)
        if self.scoreline:
            likelihood = expit(nodes)**result.wins_a * expit(-nodes)**result.wins_b
        else:
            signed = nodes if result.wins_a > result.wins_b else -nodes
            likelihood, _ = majority_link(signed, np.full(nodes.shape, result.best_of))
        weights = NORMAL_WEIGHTS * likelihood
        weights /= weights.sum()
        posterior_mean = float(weights @ nodes)
        posterior_var = float(weights @ (nodes - posterior_mean)**2)
        mean_shift = posterior_mean - (left.mean-right.mean)
        variance = left.variance + right.variance
        for team, prior, sign in ((a, left, 1), (b, right, -1)):
            gain = prior.variance / variance
            # Conditional variance at fixed difference + variance across posterior differences.
            updated_var = prior.variance * (1-gain) + gain**2 * posterior_var
            self.ratings[team] = Rating(prior.mean + sign*gain*mean_shift, updated_var,
                                        prior.count+1, result.available)


def replay(results, decisions, sigma, half_life_days):
    """Forecast before updates at equal timestamps. A request never supplies a label."""
    binary = PairFilter(sigma, half_life_days, scoreline=False)
    score = PairFilter(sigma, half_life_days, scoreline=True)
    ordered = sorted(results, key=lambda r: (r.available, r.match_id))
    observed = set()
    pos = 0
    predictions = {}
    for d in sorted(set(decisions), key=lambda d: (d.at, d.match_id)):
        while pos < len(ordered) and ordered[pos].available < d.at:
            r = ordered[pos]
            if r.match_id in observed:
                raise ValueError('Duplicate result in rating history')
            binary.update(r)
            score.update(r)
            observed.add(r.match_id)
            pos += 1
        if d.match_id in observed:
            raise ValueError('Cannot predict after observing the own result')
        teams = (d.team_a, d.team_b)
        support = min(score.ratings[t].count if t in score.ratings else 0 for t in teams)
        predictions[d] = Forecast(binary.probability(*teams, d.best_of, d.at),
                                  score.probability(*teams, d.best_of, d.at),
                                  support, ordered[pos-1].available if pos else None)
    return predictions


def select_parameters(results, target_ids, begin, stop, grid):
    past = [r for r in results if r.available < stop]
    labels = {Decision(r.match_id, r.team_a, r.team_b, r.best_of, r.start): r.wins_a > r.wins_b
              for r in past if r.match_id in target_ids and begin <= r.start < stop}
    if not labels:
        raise ValueError('Empty pre-development selection period')
    table = []
    for sigma, days in grid:
        forecasts = replay(past, labels, sigma, days)
        loss_winner, loss_score = 0., 0.
        for d, won in labels.items():
            f = forecasts[d]
            loss_winner -= log(f.winner if won else 1-f.winner)
            loss_score -= log(f.score if won else 1-f.score)
        n = len(labels)
        table.append(dict(sigma=sigma, half_life_days=days, n=n, winner_ll=loss_winner/n,
                          score_ll=loss_score/n, mean_ll=(loss_winner+loss_score)/(2*n)))
    best = min(table, key=lambda row: row['mean_ll'])
    return (best['sigma'], best['half_life_days']), table


def candidate_probability(incumbent, control, rating):
    if rating.support == 0:
        return incumbent
    return incumbent + (rating.score - control)/4

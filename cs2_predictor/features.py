"""Event-time feature engine: a result becomes available at end, never start."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd


def elo_probability(a, b):
    return 1 / (1 + 10 ** ((b - a) / 400))


@dataclass
class Record:
    end: pd.Timestamp
    win: int
    opponent: int
    opponent_elo: float


class FeatureState:
    def __init__(self):
        self.ratings = defaultdict(lambda: 1500.0)
        self.history = defaultdict(list)

    def features(self, match):
        a, b, t = match.team_a, match.team_b, pd.Timestamp(match.start)
        ha, hb = self.history[a], self.history[b]
        values = {"elo_diff": self.ratings[a] - self.ratings[b],
                  "best_of": match.best_of if match.best_of else np.nan}
        for side, history, opponent in [("a", ha, b), ("b", hb, a)]:
            for n in (5, 10, 20):
                recent = history[-n:]
                values[f"wr{n}_{side}"] = (sum(x.win for x in recent) + 1) / (len(recent) + 2)
            values[f"count30_{side}"] = sum(t - x.end <= pd.Timedelta(days=30) for x in history)
            values[f"rest_{side}"] = (t - history[-1].end).total_seconds() / 86400 if history else np.nan
            h2h = [x.win for x in history if x.opponent == opponent][-20:]
            values[f"h2h_{side}"] = (sum(h2h) + 1) / (len(h2h) + 2) if len(h2h) >= 3 else np.nan
            values[f"opp_strength_{side}"] = np.mean([x.opponent_elo for x in history[-10:]]) if history else np.nan
        return values, min(len(ha), len(hb))

    def update(self, match, snapshot=None):
        a, b = match.team_a, match.team_b
        ra, rb = self.ratings[a], self.ratings[b]
        y = int(match.winner == a)
        delta = 24 * (y - elo_probability(ra, rb))
        self.ratings[a] += delta
        self.ratings[b] -= delta
        sa, sb = snapshot if snapshot is not None else (ra, rb)
        self.history[a].append(Record(pd.Timestamp(match.end), y, b, sb))
        self.history[b].append(Record(pd.Timestamp(match.end), 1-y, a, sa))


def build_features(matches, targets=None):
    state = FeatureState()
    completed = [m for m in matches if m.status == "finished" and m.end and m.winner in (m.team_a, m.team_b)]
    target_matches = targets if targets is not None else completed
    target_ids = {m.id for m in target_matches}
    all_matches = {m.id: m for m in [*completed, *target_matches]}
    events = [(m.start, 0, m.id, m) for m in all_matches.values()]
    events += [(m.end, 1, m.id, m) for m in completed]
    snapshots = {}
    rows = []
    # Starts at a timestamp run before results at that timestamp (strictly prior).
    for _, kind, _, match in sorted(events, key=lambda e: e[:3]):
        if kind == 1:
            state.update(match, snapshots[match.id])
            continue
        snapshots[match.id] = (state.ratings[match.team_a], state.ratings[match.team_b])
        if match.id not in target_ids:
            continue
        values, count = state.features(match)
        rows.append(dict(id=match.id, start=match.start, end=match.end,
                         y=int(match.winner == match.team_a) if match.winner else None,
                         history_count=count, **values))
    return pd.DataFrame(rows)


META = {"id", "start", "end", "y", "history_count"}


def feature_columns(frame):
    return [c for c in frame.columns if c not in META]


def baseline(frame):
    p = 1 / (1 + np.power(10.0, -frame.elo_diff.to_numpy() / 400))
    # New teams retain a conservative, explicit 0.5 prior.
    weight = np.minimum(frame.history_count.to_numpy() / 10, 1)
    return np.clip(0.5 + (p - 0.5) * weight, .01, .99)

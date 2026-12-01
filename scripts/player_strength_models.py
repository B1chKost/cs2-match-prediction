"""Isolated player-feature challengers; no production imports or registration."""
import numpy as np
import pandas as pd

from scripts.native_baseline_models import NativeFeatures, swap_rich
from scripts.map_source_aggregates import SourceMapCatBoost
from scripts.player_strength_data import SCHEMA, ROSTER_KINDS, RATING_KINDS, SWING_KINDS


def player_matrix(frame, kind):
    if kind not in ('roster', 'rating', 'swing'):
        raise ValueError('Unknown player feature group')
    if 'player_schema' not in frame or not frame.player_schema.eq(SCHEMA).all():
        raise ValueError('Wrong player schema')
    kinds = ROSTER_KINDS + (RATING_KINDS if kind != 'roster' else ()) + (SWING_KINDS if kind == 'swing' else ())
    values = frame[[k+'_'+s for k in kinds for s in ('a', 'b')]].astype(float)
    if np.isinf(values.to_numpy()).any():
        raise ValueError('Infinite player feature')
    derived = {}
    for k in kinds:
        a, b = values[k+'_a'], values[k+'_b']
        derived[k+'_diff'] = a-b
        derived[k+'_sum'] = a+b
    return pd.concat([values, values.isna().astype(float).add_suffix('__missing'),
                      pd.DataFrame(derived, index=values.index)], axis=1)


class PlayerCatBoost:
    input_schema = SCHEMA

    def __init__(self, kind):
        self.kind = kind

    def fit(self, frame, cutoff):
        from catboost import CatBoostClassifier
        at = pd.Timestamp(cutoff)
        if (at.tzinfo is None or (pd.to_datetime(frame.end, utc=True, format='ISO8601') >= at).any()
                or set(frame.y) != {0, 1} or frame.id.duplicated().any()):
            raise ValueError('Invalid player training labels or cutoff')
        self.base_ = NativeFeatures('rich').fit(frame)
        data = pd.concat([self.matrix(frame), self.matrix(swap_rich(frame))], ignore_index=True)
        weights = np.where(frame.tier.isin(['S', 'A', 'B']), 1., .25)
        self.estimator_ = CatBoostClassifier(iterations=150, depth=2, learning_rate=.04,
            l2_leaf_reg=10, loss_function='Logloss', random_seed=42, thread_count=2,
            verbose=False, allow_writing_files=False)
        self.estimator_.fit(data, np.r_[frame.y, 1-frame.y], sample_weight=np.r_[weights, weights]*.5)
        self.cutoff_ = at.isoformat(); self.target_unit_ = 'series'; self.fit_rows_ = len(frame)
        return self

    def matrix(self, frame):
        return pd.concat([self.base_.transform(frame), player_matrix(frame, self.kind)], axis=1)

    def predict(self, frame):
        a = self.estimator_.predict_proba(self.matrix(frame))[:, 1]
        b = self.estimator_.predict_proba(self.matrix(swap_rich(frame)))[:, 1]
        return np.clip((a+1-b)/2, .01, .99)


class PlayerMapCatBoost(SourceMapCatBoost):
    def matrix(self, rows):
        base = super().matrix(rows)
        values = player_matrix(pd.DataFrame([r['features'] for r in rows]), 'swing')
        return pd.concat([base, values], axis=1)

"""Map-target research models; isolated from production series predictors."""
import math

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, vstack

from cs2_predictor.maps import instant
from cs2_predictor.map_training import FEATURE_SETS
from scripts.team_strength_models import team_matrix

METRICS = ('round_share', 'ct_win', 't_win', 'fullbuy_win', 'adr', 'opening', 'trade')
SIDE_COUNTS = ['history_' + s for s in ('a','b')] + ['panda_history_' + s for s in ('a','b')]
SIDE_COUNTS += [name + '_' + s for name in ('map_count','n30','n90','n180') for s in ('a','b')]
GROUP_COLUMNS = [name + '_' + field + '_' + side for name in METRICS
                 for field in ('value','n','coverage') for side in ('a','b')]


def partial_map_features(target, history):
    cutoff = instant(target['start'])
    prior = [h for h in history if h.get('source_kind') == 'rlin_map' and h.get('qc_passed') is True
             and h['series_id'] != target['series_id'] and h.get('ended_at') and h.get('available_at')
             and instant(h['ended_at']) < cutoff and instant(h['available_at']) < cutoff]
    result = {}
    for name in METRICS:
        for side in ('a','b'):
            observations = []
            for h in prior:
                if h.get('aggregate_groups', {}).get(name) is not True:
                    continue
                m = h.get('aggregates', {}).get(target['team_' + side], {}).get(name, {})
                n, value = m.get('n', 0), m.get('value')
                if (type(n) in (float,int) and math.isfinite(n) and n > 0
                        and type(value) in (float,int) and math.isfinite(value)):
                    observations.append((value,n))
            count = sum(n for _,n in observations)
            result[name + '_value_' + side] = sum(v*n for v,n in observations)/count if count else np.nan
            result[name + '_n_' + side] = count
            result[name + '_coverage_' + side] = len(observations)
    return result


def swap_maps(rows):
    swapped = []
    for r in rows:
        f = r.get('features', {})
        reverse = dict(f)
        for key, value in f.items():
            if key.endswith('_diff'):
                reverse[key] = -value if value is not None else None
            elif key.endswith(('_a','_b')):
                # Absent side fields are implicit missing values, not constants
                # belonging to the original orientation.
                other=key[:-1]+('b' if key.endswith('_a') else 'a')
                reverse[key],reverse[other]=f.get(other),value
        row = {**r, 'team_a': r['team_b'], 'team_b': r['team_a'], 'features': reverse}
        if 'team_a_win' in r:
            row['team_a_win'] = 1-r['team_a_win']
        swapped.append(row)
    return swapped


def validate_fit(rows, cutoff):
    at = instant(cutoff)
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Require unique map rows')
    if any(not r.get('qc_passed') or r['team_a'] == r['team_b'] or r['team_a_win'] not in (0,1) for r in rows):
        raise ValueError('Invalid map label or teams')
    if any(not r.get('ended_at') or not r.get('available_at') or instant(r['start']) >= at
           or instant(r['ended_at']) >= at or instant(r['available_at']) >= at for r in rows):
        raise ValueError('Training cutoff violated')
    if len({r.get('schema') for r in rows}) != 1:
        raise ValueError('Cannot mix map schemas')


class NativeMapCatBoost:
    def __init__(self, kind='signed'):
        if kind not in ('signed', 'context'):
            raise ValueError('Unknown native map representation')
        self.kind = kind

    def matrix(self, rows):
        columns = list(FEATURE_SETS['C'])
        if self.kind == 'context':
            columns += SIDE_COUNTS + GROUP_COLUMNS
        values = pd.DataFrame([{key:r.get('features', {}).get(key, np.nan) for key in columns} for r in rows], columns=columns).astype(float)
        if np.isinf(values.to_numpy()).any():
            raise ValueError('Infinite map input')
        if self.kind == 'signed':
            extras = {m + ':' + key: np.where([r['map_name'] == m for r in rows], values[key], 0.)
                      for m in self.maps_ for key in columns}
            return pd.concat([values, pd.DataFrame(extras, index=values.index)], axis=1)
        missing = values.isna().astype(float).add_suffix('__missing')
        result = pd.concat([values, missing], axis=1)
        result['map_name'] = [r['map_name'] for r in rows]
        return result

    def fit(self, rows, cutoff):
        from catboost import CatBoostClassifier
        validate_fit(rows, cutoff)
        self.maps_ = sorted({r['map_name'] for r in rows})
        self.schema_ = rows[0]['schema']
        self.target_unit_, self.fit_cutoff_ = 'map', cutoff
        data = self.matrix([*rows, *swap_maps(rows)])
        labels = np.array([r['team_a_win'] for r in rows])
        self.estimator_ = CatBoostClassifier(iterations=60, depth=3, learning_rate=.05, l2_leaf_reg=3,
            loss_function='Logloss', random_seed=42, thread_count=2, verbose=False, allow_writing_files=False,
            nan_mode='Min', cat_features=['map_name'] if self.kind == 'context' else [])
        self.estimator_.fit(data, np.r_[labels, 1-labels], sample_weight=np.full(2*len(rows), .5))
        return self

    def predict(self, rows):
        if any(r.get('schema') != self.schema_ for r in rows):
            raise ValueError('Incompatible map schema')
        a = self.estimator_.predict_proba(self.matrix(rows))[:,1]
        b = self.estimator_.predict_proba(self.matrix(swap_maps(rows)))[:,1]
        return np.clip((a+1-b)/2, 1e-6, 1-1e-6)


class MapTeamModel:
    def __init__(self, map_scale=0.):
        self.map_scale = map_scale

    def matrix(self, rows):
        base = team_matrix(pd.DataFrame(rows), self.teams_)
        lookup = {key:i for i,key in enumerate(self.team_maps_)}
        indices, columns, values = [], [], []
        for i,r in enumerate(rows):
            for side,sign in (('a',1.),('b',-1.)):
                key = (r['team_'+side], r['map_name'])
                if key in lookup:
                    indices.append(i);columns.append(lookup[key]);values.append(sign*self.map_scale)
        extra = csr_matrix((values,(indices,columns)), shape=(len(rows),len(lookup)))
        return hstack([base,extra],format='csr')

    def fit(self, rows, cutoff):
        from sklearn.linear_model import LogisticRegression
        validate_fit(rows, cutoff)
        self.target_unit_, self.fit_cutoff_, self.schema_ = 'map', cutoff, rows[0]['schema']
        self.teams_ = sorted({r['team_'+s] for r in rows for s in ('a','b')})
        self.team_maps_ = sorted({(r['team_'+s],r['map_name']) for r in rows for s in ('a','b')}) if self.map_scale else []
        x = self.matrix(rows);y = np.array([r['team_a_win'] for r in rows])
        self.estimator_ = LogisticRegression(C=1.,fit_intercept=False,max_iter=1000,random_state=42)
        self.estimator_.fit(vstack([x,-x]),np.r_[y,1-y],sample_weight=np.full(2*len(rows),.5))
        return self

    def predict(self, rows):
        if any(r.get('schema') != self.schema_ for r in rows):
            raise ValueError('Incompatible map schema')
        return self.estimator_.predict_proba(self.matrix(rows))[:,1]

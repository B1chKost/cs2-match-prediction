"""Chronological BO baseline plus native CatBoost residual; research only."""
from collections import Counter

import numpy as np
import pandas as pd
from scipy.special import expit,logit

from scripts.baseline_research_models import apply_policy
from scripts.native_baseline_models import NativeFeatures,swap_rich
from scripts.series_support_models import instant

PRIOR_SCHEMA='bo-offset-prior-v1'


def attach_prior(features, strength, frozen, past):
    if (not features.id.reset_index(drop=True).equals(strength.id.reset_index(drop=True))
            or any(not np.array_equal(features[c],strength[c]) for c in ('team_a','team_b','best_of'))
            or not pd.to_datetime(features.start,utc=True,format='ISO8601').reset_index(drop=True).equals(
                pd.to_datetime(strength.start,utc=True,format='ISO8601').reset_index(drop=True))):
        raise ValueError('Prior and feature rows differ')
    cutoff=None;counts=Counter()
    if frozen is None:
        raw=np.full(len(features),.5)
    else:
        cutoff=instant(frozen.cutoff_)
        if (pd.to_datetime(features.start,utc=True,format='ISO8601')<=cutoff).any() or (pd.to_datetime(past.end,utc=True,format='ISO8601')>=cutoff).any():
            raise ValueError('Prior must be fitted strictly before each target')
        counts.update(past.team_a);counts.update(past.team_b)
        raw=frozen.predict(strength)
    prior=apply_policy(raw,strength,'smooth')
    if not np.isfinite(prior).all():raise ValueError('Invalid BO prior')
    result=features.copy()
    result['bt_logit']=logit(prior)
    for side in ('a','b'):result['bt_support_'+side]=[counts[t] for t in result['team_'+side]]
    result['prior_cutoff']=cutoff.isoformat() if cutoff is not None else None
    result['prior_schema']=PRIOR_SCHEMA
    return result


class OffsetCatBoost:
    input_schema='series-bo-offset-v1'

    @staticmethod
    def _validate_prior(frame):
        if 'prior_schema' not in frame or not frame.prior_schema.eq(PRIOR_SCHEMA).all():
            raise ValueError('Wrong BO prior schema')
        if not np.isfinite(frame.bt_logit.to_numpy(float)).all():raise ValueError('Invalid prior logit')
        cutoffs=pd.to_datetime(frame.prior_cutoff,utc=True,format='ISO8601')
        if ((cutoffs>=pd.to_datetime(frame.start,utc=True,format='ISO8601'))&cutoffs.notna()).any():
            raise ValueError('Future prior cutoff')

    def fit(self, frame, cutoff):
        from catboost import CatBoostClassifier,Pool
        self._validate_prior(frame)
        at=instant(cutoff)
        if (pd.to_datetime(frame.end,utc=True,format='ISO8601')>=at).any() or set(frame.y)!={0,1}:
            raise ValueError('Invalid training labels or cutoff')
        self.features_=NativeFeatures('rich_bt').fit(frame)
        mirror=swap_rich(frame)
        data=pd.concat([self.features_.transform(frame),self.features_.transform(mirror)],ignore_index=True)
        weights=np.where(frame.tier.isin(['S','A','B']),1.,.25)
        pool=Pool(data,label=np.r_[frame.y,1-frame.y],baseline=np.r_[frame.bt_logit,-frame.bt_logit],weight=np.r_[weights,weights]*.5)
        self.estimator_=CatBoostClassifier(iterations=150,depth=2,learning_rate=.04,l2_leaf_reg=10,
            loss_function='Logloss',random_seed=42,thread_count=2,verbose=False,allow_writing_files=False,boost_from_average=False)
        self.estimator_.fit(pool)
        self.cutoff_=at.isoformat();self.target_unit_='series'
        return self

    def predict(self, frame):
        self._validate_prior(frame)
        reverse=swap_rich(frame)
        # The saved trees contain the residual; the external baseline is added
        # explicitly, so no Pool prediction convention can silently drop it.
        a=self.estimator_.predict(self.features_.transform(frame),prediction_type='RawFormulaVal')
        b=self.estimator_.predict(self.features_.transform(reverse),prediction_type='RawFormulaVal')
        p=(expit(frame.bt_logit.to_numpy()+a)+1-expit(reverse.bt_logit.to_numpy()+b))/2
        if not np.isfinite(p).all():raise ValueError('Nonfinite offset prediction')
        return np.clip(p,.01,.99)

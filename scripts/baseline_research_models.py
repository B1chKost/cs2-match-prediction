"""Isolated experimental schema; never imported by production inference."""
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from cs2_predictor.features import baseline
from cs2_predictor.symmetric import RAW_COLUMNS, PAIRS, validate_frame

SCHEMA='baseline-research-20261117-v1'


def numeric(frame):
    validate_frame(frame)
    if 'history_count' not in frame:
        raise ValueError('Missing history_count')
    values=frame[RAW_COLUMNS+['history_count']].astype(float).copy()
    if np.isinf(values.to_numpy()).any():
        raise ValueError('Infinite research input')
    if not (values.best_of.isna()|values.best_of.isin([1,3,5])).all():
        raise ValueError('best_of must be 1/3/5 or unknown')
    if values.history_count.isna().any() or (values.history_count<0).any():
        raise ValueError('Invalid history_count')
    for pair in PAIRS:
        for side in ('a','b'):
            column=f'{pair}_{side}'
            if values[column].eq(-999).any():
                raise ValueError('Adapt legacy sentinel explicitly')
            if pair in ('count30','rest'):
                if (values[column]<0).any():
                    raise ValueError('Negative activity/rest')
                values[column]=np.log1p(values[column])
            if pair.startswith('wr') and not (values[column].isna()|values[column].between(0,1)).all():
                raise ValueError('Win rate outside 0..1')
    return values


def elo_prior(frame):
    return baseline(frame.assign(elo_diff=frame.elo_diff.fillna(0)))


class ResearchFeatures:
    def __init__(self, variant='base'):
        self.variant = variant

    def fit(self, frame):
        if self.variant not in ('base','minimal','shared_bo','reliability','context'):
            raise ValueError('Unknown representation')
        values=numeric(frame)
        self.medians_={}
        for pair in PAIRS:
            observed=values[[pair+'_a',pair+'_b']].to_numpy().ravel()
            observed=observed[~np.isnan(observed)]
            self.medians_[pair]=float(np.median(observed)) if len(observed) else 0.
        odd=self._odd(values)
        self.caps_=np.quantile(np.abs(odd.to_numpy()),.98,axis=0)
        self.caps_=np.where(self.caps_>1e-12,self.caps_,1.)
        clipped=np.clip(odd.to_numpy(),-self.caps_,self.caps_)
        self.scales_=np.sqrt(np.mean(clipped**2,axis=0))
        self.scales_=np.where(self.scales_>1e-12,self.scales_,1.)
        self.fit_rows_=len(frame)
        self.base_names_=odd.columns.tolist()
        return self

    def _odd(self,values):
        columns={'elo_diff':values.elo_diff.fillna(0)}
        for pair in PAIRS:
            if self.variant=='minimal' and pair not in ('wr20','count30','rest','opp_strength'):
                continue
            a,b=values[pair+'_a'],values[pair+'_b']
            columns[pair+'_diff']=a.fillna(self.medians_[pair])-b.fillna(self.medians_[pair])
            columns[pair+'_missing_diff']=a.isna().astype(float)-b.isna().astype(float)
        return pd.DataFrame(columns,index=values.index)

    def transform(self, frame):
        values=numeric(frame)
        odd=self._odd(values)
        array=np.clip(odd.to_numpy(),-self.caps_,self.caps_)/self.scales_
        result=pd.DataFrame(array,columns=odd.columns,index=frame.index)
        if self.variant in ('shared_bo','reliability'):
            factor=(values.best_of.fillna(3)-3)/8 if self.variant=='shared_bo' else values.history_count/(values.history_count+10)
            suffix='__bo' if self.variant=='shared_bo' else '__reliability'
            result=pd.concat([result,result.mul(factor,axis=0).add_suffix(suffix)],axis=1)
        if self.variant=='context':
            result['context_history']=np.log1p(values.history_count)/np.log(101)
            # Counts were log-transformed per side: their sum is swap-even.
            result['context_activity']=values.count30_a.fillna(0)+values.count30_b.fillna(0)
            result['context_bo']=values.best_of.fillna(3)/3
            result['context_abs_elo']=np.minimum(values.elo_diff.fillna(0).abs()/400,4)
        return result


def temporal_split(frame, start, end):
    start,end=pd.Timestamp(start),pd.Timestamp(end)
    if start.tzinfo is None or end.tzinfo is None or start>=end:
        raise ValueError('Require increasing aware boundaries')
    begins=pd.to_datetime(frame.start,utc=True,format='ISO8601')
    ends=pd.to_datetime(frame.end,utc=True,format='ISO8601')
    train=frame[(begins<start)&(ends<start)].copy()
    val=frame[(begins>=start)&(begins<end)&(ends<end)].copy()
    return train,val


def apply_policy(raw, frame, policy):
    raw=np.asarray(raw,dtype=float)
    if raw.shape!=(len(frame),) or not np.isfinite(raw).all() or ((raw<0)|(raw>1)).any():
        raise ValueError('Invalid probabilities')
    n=frame.history_count.to_numpy(float)
    if not np.isfinite(n).all() or (n<0).any():
        raise ValueError('Invalid history_count')
    if policy=='raw':
        p=raw
    else:
        if policy=='historical':
            weight=np.where(n<5,0,np.minimum(n/20,1))
        elif policy=='smooth':
            weight=n/(n+10)
        else:
            raise ValueError('Unknown history policy')
        p=elo_prior(frame)*(1-weight)+raw*weight
    return np.clip(p,.01,.99)


class FitBudget:
    def __init__(self, root, maximum):
        self.root,self.maximum=Path(root),maximum
        self.root.mkdir(parents=True,exist_ok=True)

    def claim(self, key):
        if not re.fullmatch(r'[A-Za-z0-9_-]+',key):
            raise ValueError('Unsafe fit key')
        path=self.root/(key+'.json')
        if path.exists():
            raise FileExistsError('Fit already claimed')
        count=len(list(self.root.glob('*.json')))
        if count>=self.maximum:
            raise ValueError('Research fit budget exhausted')
        with path.open('x',encoding='utf-8') as out:
            json.dump(dict(key=key,fit_count=1,sequence=count+1,claimed_at=pd.Timestamp.now(tz='UTC').isoformat()),out)


def fit_temperature(y,p):
    """Zero-intercept calibration; caller must supply train-only OOF predictions."""
    y,p=np.asarray(y),np.asarray(p,dtype=float)
    if y.shape!=p.shape or not len(y) or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Invalid calibration data')
    logits=logit(np.clip(p,1e-6,1-1e-6))
    def objective(slope):
        z=slope*logits
        return float(np.mean(np.logaddexp(0,z)-y*z)+.01*(slope-1)**2)
    fitted=minimize_scalar(objective,bounds=(0,4),method='bounded',options={'xatol':1e-10})
    if not fitted.success:
        raise RuntimeError('Slope optimizer did not converge')
    return float(fitted.x)


def temperature(p,slope):
    return np.clip(expit(slope*logit(np.clip(p,1e-6,1-1e-6))),.01,.99)


class ResearchClassifier:
    input_schema=SCHEMA

    def __init__(self,spec):
        self.spec=dict(spec)

    def fit(self,frame,y,cutoff):
        from catboost import CatBoostClassifier
        from sklearn.linear_model import LogisticRegression
        from cs2_predictor.symmetric_v3 import SymmetricBaselineClassifierV3
        numeric(frame)
        y=np.asarray(y)
        if y.shape!=(len(frame),) or set(y)!={0,1}:
            raise ValueError('Require matching binary labels and both classes')
        cutoff=pd.Timestamp(cutoff)
        if cutoff.tzinfo is None:
            raise ValueError('Aware fit cutoff required')
        if (pd.to_datetime(frame.end,utc=True,format='ISO8601')>=cutoff).any():
            raise ValueError('Training label not available before cutoff')
        self.cutoff_=cutoff.isoformat()
        self.classes_=np.array([0,1])
        family=self.spec['family']
        if family=='elo':
            self.slope_=fit_temperature(y,elo_prior(frame))
            return self
        if family=='v3':
            self.estimator_=SymmetricBaselineClassifierV3('logistic').fit(frame[RAW_COLUMNS],y)
            return self
        variant=self.spec.get('variant','base')
        self.features_=ResearchFeatures(variant).fit(frame)
        direct=self.features_.transform(frame)
        inverse=direct.copy()
        odd=[not c.startswith('context_') for c in direct.columns]
        inverse.loc[:,odd]=-inverse.loc[:,odd]
        x=pd.concat([direct,inverse],ignore_index=True)
        labels=np.r_[y,1-y]
        weights=np.ones(len(frame))
        if self.spec.get('decay'):
            ages=(cutoff-pd.to_datetime(frame.start,utc=True,format='ISO8601')).dt.total_seconds()/86400
            weights=np.exp(-ages.to_numpy()/90)
            weights/=weights.mean()
        self.sample_weight_sum_=float(weights.sum())
        if family=='logistic':
            self.estimator_=LogisticRegression(C=self.spec['C'],fit_intercept=False,max_iter=1000,random_state=42)
        elif family=='catboost':
            self.estimator_=CatBoostClassifier(iterations=self.spec['iterations'],depth=self.spec['depth'],learning_rate=.04,
                        l2_leaf_reg=10,loss_function='Logloss',random_seed=42,thread_count=2,verbose=False,allow_writing_files=False)
        else:
            raise ValueError('Unknown family')
        self.estimator_.fit(x,labels,sample_weight=np.r_[weights,weights]*.5)
        return self

    def predict_proba(self,frame):
        numeric(frame)
        family=self.spec['family']
        if family=='elo':
            p=temperature(elo_prior(frame),self.slope_)
        elif family=='v3':
            return self.estimator_.predict_proba(frame[RAW_COLUMNS])
        else:
            direct=self.features_.transform(frame)
            inverse=direct.copy()
            odd=[not c.startswith('context_') for c in direct.columns]
            inverse.loc[:,odd]=-inverse.loc[:,odd]
            p=(self.estimator_.predict_proba(direct)[:,1]+1-self.estimator_.predict_proba(inverse)[:,1])/2
        if not np.isfinite(p).all():
            raise ValueError('Nonfinite research inference')
        return np.column_stack([1-p,p])

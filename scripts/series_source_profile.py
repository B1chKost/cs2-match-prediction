"""Series features from admitted source map results, separate from event data."""
from math import isfinite

import numpy as np
import pandas as pd

from cs2_predictor.maps import instant
from scripts.native_baseline_models import NativeFeatures,swap_rich

KINDS=('source_adr_value','source_adr_rounds','source_adr_maps','source_score_share','source_score_rounds','source_score_maps')
COLUMNS=[name+'_'+side for name in KINDS for side in ('a','b')]
SCHEMA='series-source-profile-v1'


def profile_features(target,history):
    at=instant(target['start']);pair={target['team_a'],target['team_b']}
    values={side:dict(won=0,rounds=0,maps=0,adr_sum=0.,adr_rounds=0,adr_maps=0) for side in ('a','b')}
    for h in history:
        if h.get('source_kind')!='rlin_map' or h.get('qc_passed') is not True or h['series_id']==target['series_id']:
            continue
        if not h.get('ended_at') or not h.get('available_at') or instant(h['ended_at'])>=at or instant(h['available_at'])>=at:
            continue
        if {h['team_a'],h['team_b']}==pair and abs((instant(h['start'])-instant(target.get('series_start',target['start']))).total_seconds())<=10800:
            continue
        scores=h.get('round_score',{})
        if set(scores)!={h['team_a'],h['team_b']} or any(type(v) is not int or v<0 for v in scores.values()) or sum(scores.values())<=0:
            continue
        rounds=sum(scores.values())
        for side in ('a','b'):
            team=target['team_'+side]
            if team not in scores:continue
            row=values[side];row['won']+=scores[team];row['rounds']+=rounds;row['maps']+=1
            obs=h.get('source_adr',{}).get(team,{})
            adr=obs.get('value')
            if type(adr) in (int,float) and isfinite(adr) and 0<=adr<=500 and obs.get('rounds')==rounds:
                row['adr_sum']+=adr*rounds;row['adr_rounds']+=rounds;row['adr_maps']+=1
    result={}
    for side,row in values.items():
        result.update({
            'source_adr_value_'+side:row['adr_sum']/row['adr_rounds'] if row['adr_rounds'] else np.nan,
            'source_adr_rounds_'+side:row['adr_rounds'],'source_adr_maps_'+side:row['adr_maps'],
            'source_score_share_'+side:row['won']/row['rounds'] if row['rounds'] else np.nan,
            'source_score_rounds_'+side:row['rounds'],'source_score_maps_'+side:row['maps']})
    return result


class ProfileFeatures:
    def fit(self,frame):
        self.base_=NativeFeatures('rich').fit(frame)
        return self

    def transform(self,frame):
        if 'source_profile_schema' not in frame or not frame.source_profile_schema.eq(SCHEMA).all():
            raise ValueError('Wrong source profile schema')
        values=frame[COLUMNS].astype(float)
        if np.isinf(values.to_numpy()).any():raise ValueError('Infinite source profile')
        derived={}
        for name in KINDS:
            a,b=values[name+'_a'],values[name+'_b']
            derived[name+'_diff']=a-b;derived[name+'_sum']=a+b
        return pd.concat([self.base_.transform(frame),values,values.isna().astype(float).add_suffix('__missing'),pd.DataFrame(derived,index=frame.index)],axis=1)


class ProfileCatBoost:
    input_schema=SCHEMA

    def fit(self,frame,cutoff):
        from catboost import CatBoostClassifier
        at=pd.Timestamp(cutoff)
        if at.tzinfo is None or (pd.to_datetime(frame.end,utc=True,format='ISO8601')>=at).any() or set(frame.y)!={0,1}:
            raise ValueError('Invalid training labels or cutoff')
        self.features_=ProfileFeatures().fit(frame)
        data=pd.concat([self.features_.transform(frame),self.features_.transform(swap_rich(frame))],ignore_index=True)
        weights=np.where(frame.tier.isin(['S','A','B']),1.,.25)
        self.estimator_=CatBoostClassifier(iterations=150,depth=2,learning_rate=.04,l2_leaf_reg=10,loss_function='Logloss',
            random_seed=42,thread_count=2,verbose=False,allow_writing_files=False)
        self.estimator_.fit(data,np.r_[frame.y,1-frame.y],sample_weight=np.r_[weights,weights]*.5)
        self.cutoff_=at.isoformat();self.target_unit_='series'
        return self

    def predict(self,frame):
        a=self.estimator_.predict_proba(self.features_.transform(frame))[:,1]
        b=self.estimator_.predict_proba(self.features_.transform(swap_rich(frame)))[:,1]
        return np.clip((a+1-b)/2,.01,.99)

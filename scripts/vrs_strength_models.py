"""Dated team-strength challengers, isolated from production and player study."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from cs2_predictor.maps import instant
from scripts.player_strength_data import PlayerHistory
from scripts.player_strength_models import PlayerCatBoost, player_matrix
from scripts.series_bo_models import majority_link

SCHEMA='vrs-pre-match-strength-v1'
KINDS=('vrs_points','vrs_rank','vrs_age','vrs_covered')


def vrs_features(target, snapshots, historical=False):
    at=instant(target['start']);snapshot=PlayerHistory([],snapshots,historical).snapshot(at)
    result={'vrs_schema':SCHEMA}
    for side in ('a','b'):
        row=snapshot['teams'].get(target['team_'+side]) if snapshot else None
        result.update({
            'vrs_points_'+side:float(row['points']) if row else np.nan,
            'vrs_rank_'+side:float(row['rank']) if row else np.nan,
            'vrs_age_'+side:(at-instant(snapshot['nominal_date'])).total_seconds()/86400 if row else np.nan,
            'vrs_covered_'+side:float(row is not None)})
    return result


def vrs_matrix(frame):
    if 'vrs_schema' not in frame or not frame.vrs_schema.eq(SCHEMA).all():
        raise ValueError('Wrong VRS schema')
    values=frame[[k+'_'+s for k in KINDS for s in ('a','b')]].astype(float)
    if np.isinf(values.to_numpy()).any() or (values<0).any().any():
        raise ValueError('Infinite or negative VRS feature')
    derived={}
    for k in KINDS:
        a,b=values[k+'_a'],values[k+'_b']
        derived[k+'_diff']=a-b;derived[k+'_sum']=a+b
    return pd.concat([values,values.isna().astype(float).add_suffix('__missing'),pd.DataFrame(derived,index=values.index)],axis=1)


class VrsCatBoost(PlayerCatBoost):
    def __init__(self, players=False):
        super().__init__('swing')
        self.players = players

    def matrix(self, frame):
        parts=[self.base_.transform(frame),vrs_matrix(frame)]
        if self.players:
            parts.append(player_matrix(frame,'swing'))
        return pd.concat(parts,axis=1)


class VrsScale:
    def fit(self, frame, cutoff):
        at=pd.Timestamp(cutoff);vrs_matrix(frame)
        if at.tzinfo is None or (pd.to_datetime(frame.end,utc=True,format='ISO8601')>=at).any() or set(frame.y)!={0,1}:
            raise ValueError('Invalid VRS training cutoff or labels')
        delta=(frame.vrs_points_a-frame.vrs_points_b).to_numpy(float)/400
        bo=frame.best_of.to_numpy(float);valid=np.isfinite(delta)&np.isin(bo,[1,3,5])
        if not valid.any():
            raise ValueError('No VRS covered training labels')
        d,b,y=delta[valid],bo[valid],frame.y.to_numpy(float)[valid]
        weights=np.where(frame.tier.isin(['S','A','B']),1.,.25)[valid]
        def objective(theta):
            p=np.clip(majority_link(theta*d,b)[0],1e-12,1-1e-12)
            return float(-np.sum(weights*(y*np.log(p)+(1-y)*np.log1p(-p)))+.5*theta**2)
        result=minimize_scalar(objective,bounds=(0.,8.),method='bounded',options={'xatol':1e-8,'maxiter':500})
        if not result.success:
            raise RuntimeError('VRS scalar optimization failed')
        self.theta_=float(result.x);self.cutoff_=at.isoformat();self.train_rows_=int(valid.sum());self.target_unit_='series'
        return self

    def predict(self, frame, fallback):
        vrs_matrix(frame);p=np.asarray(fallback,float).copy()
        if p.shape!=(len(frame),) or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():
            raise ValueError('Invalid VRS fallback probabilities')
        delta=(frame.vrs_points_a-frame.vrs_points_b).to_numpy(float)/400
        bo=frame.best_of.to_numpy(float);valid=np.isfinite(delta)&np.isin(bo,[1,3,5])
        p[valid]=majority_link(self.theta_*delta[valid],bo[valid])[0]
        return p

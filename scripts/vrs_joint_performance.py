"""Seven-coefficient joint VRS/performance likelihood, isolated from frozen models."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from scripts.player_strength_data import SCHEMA as PLAYER_SCHEMA
from scripts.vrs_strength_models import vrs_matrix
from scripts.series_bo_models import majority_link

PERFORMANCE=('opponent_residual','ewma_form','player_rating_mean','player_adr_mean','player_kast_mean','player_swing_mean')
SCHEMA='vrs-joint-performance-v1'


def observed_differences(frame):
    if 'player_schema' not in frame or not frame.player_schema.eq(PLAYER_SCHEMA).all():
        raise ValueError('Wrong player schema for performance observations')
    a=frame[[key+'_a' for key in PERFORMANCE]].to_numpy(float)
    b=frame[[key+'_b' for key in PERFORMANCE]].to_numpy(float)
    if np.isinf(a).any() or np.isinf(b).any():raise ValueError('Infinite performance observation')
    result=a-b
    if np.isinf(result).any():raise ValueError('Overflowed performance difference')
    return result


def pair_differences(frame):
    return np.nan_to_num(observed_differences(frame),nan=0.)


def training_scales(frame):
    values=observed_differences(frame);count=np.isfinite(values).sum(axis=0)
    total=np.nansum(values**2,axis=0)
    scales=np.sqrt(np.divide(total,count,out=np.ones(len(PERFORMANCE)),where=count>0))
    if not np.isfinite(scales).all():raise ValueError('Invalid training normalization')
    return np.where(scales>1e-12,scales,1.)


def objective_gradient(coefficients,matrix,labels,best_of,weights):
    c=np.asarray(coefficients,float);x=np.asarray(matrix,float)
    y=np.asarray(labels,float);bo=np.asarray(best_of,float);w=np.asarray(weights,float)
    if (c.shape!=(7,) or x.ndim!=2 or x.shape!=(len(y),7) or w.shape!=y.shape or bo.shape!=y.shape
            or not np.isfinite(c).all() or not np.isfinite(x).all() or not np.isin(y,[0,1]).all()
            or not np.isfinite(w).all() or (w<0).any()):raise ValueError('Invalid joint likelihood arrays')
    probability,derivative=majority_link(x@c,bo)
    p=np.clip(probability,1e-12,1-1e-12)
    penalty=np.array([1.,10.,10.,10.,10.,10.,10.])
    loss=-np.sum(w*(y*np.log(p)+(1-y)*np.log1p(-p)))+.5*np.dot(penalty*c,c)
    slope=w*(p-y)*derivative/(p*(1-p))
    slope[(probability<=1e-12)|(probability>=1-1e-12)]=0.
    return float(loss),x.T@slope+penalty*c


class JointPerformance:
    input_schema=SCHEMA

    def design(self,frame):
        vrs_matrix(frame)
        bo=frame.best_of.to_numpy(float)
        if np.isinf(bo).any():raise ValueError('Infinite BO')
        delta=(frame.vrs_points_a-frame.vrs_points_b).to_numpy(float)/400
        performance=pair_differences(frame)/self.scales_
        return np.column_stack([delta,performance]),np.isfinite(delta)&np.isin(bo,[1,3,5])

    def fit(self,frame,cutoff):
        at=pd.Timestamp(cutoff);end=pd.to_datetime(frame.end,utc=True,format='ISO8601')
        start=pd.to_datetime(frame.start,utc=True,format='ISO8601')
        if (at.tzinfo is None or frame.id.duplicated().any() or not frame.y.isin([0,1]).all()
                or end.isna().any() or start.isna().any() or (end>=at).any() or (end<=start).any()):
            raise ValueError('Invalid joint training labels, IDs or cutoff')
        self.scales_=np.ones(len(PERFORMANCE));_,valid=self.design(frame);train=frame.loc[valid]
        if set(train.y)!={0,1}:raise ValueError('Need both eligible training labels')
        self.scales_=training_scales(train);x,_=self.design(train)
        weights=np.where(train.tier.isin(['S','A','B']),1.,.25)
        result=minimize(objective_gradient,np.r_[1.,np.zeros(len(PERFORMANCE))],
            args=(x,train.y.to_numpy(float),train.best_of.to_numpy(float),weights),jac=True,method='L-BFGS-B',
            bounds=[(0.,8.),*[(None,None)]*len(PERFORMANCE)],options={'maxiter':500,'ftol':1e-12,'gtol':1e-8})
        if not result.success:raise RuntimeError('Joint optimizer failed: '+str(result.message))
        self.coefficients_=np.asarray(result.x,float);self.cutoff_=at.isoformat();self.target_unit_='series'
        self.fit_rows_=len(train);self.training_ids_=train.id.astype(int).tolist()
        self.objective_=float(result.fun);self.iterations_=int(result.nit)
        return self

    def predict(self,frame,fallback):
        p=np.asarray(fallback,float).copy()
        if p.shape!=(len(frame),) or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():
            raise ValueError('Invalid joint fallback')
        x,valid=self.design(frame)
        p[valid]=majority_link(x[valid]@self.coefficients_,frame.best_of.to_numpy(float)[valid])[0]
        return p

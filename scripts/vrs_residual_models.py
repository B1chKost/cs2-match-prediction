"""Past-only VRS offsets and latent map priors, isolated from frozen serving code."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.native_baseline_models import NativeFeatures, swap_rich
from scripts.player_strength_models import player_matrix
from scripts.vrs_strength_models import VrsScale, vrs_matrix


def probabilities(values, count):
    p=np.asarray(values,float)
    if p.shape!=(count,) or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():
        raise ValueError('Invalid prior/fallback probability vector')
    return p


def symmetric_offset(raw, reverse_raw, prior):
    raw=np.asarray(raw,float);reverse=np.asarray(reverse_raw,float)
    p=probabilities(prior,len(raw))
    if raw.shape!=p.shape or reverse.shape!=p.shape or not np.isfinite(raw).all() or not np.isfinite(reverse).all():
        raise ValueError('Invalid residual logits')
    base=logit(np.clip(p,1e-6,1-1e-6))
    return (expit(base+raw)+1-expit(-base+reverse))/2


def covered(frame):
    vrs_matrix(frame)
    return (np.isfinite(frame.vrs_points_a.to_numpy(float))
            &np.isfinite(frame.vrs_points_b.to_numpy(float))
            &np.isin(frame.best_of.to_numpy(float),[1,3,5]))


def monthly_priors(frame, model_factory=VrsScale, claim=lambda key:None):
    """January cold prior; later months use only labels ended before month start."""
    if frame.id.duplicated().any() or not frame.index.is_unique:
        raise ValueError('Unique series IDs and row indices required')
    vrs_matrix(frame)
    start=pd.to_datetime(frame.start,utc=True,format='ISO8601')
    end=pd.to_datetime(frame.end,utc=True,format='ISO8601')
    if start.isna().any() or end.isna().any() or (end<=start).any() or not frame.y.isin([0,1]).all():
        raise ValueError('Invalid prior source chronology or labels')
    months=start.dt.strftime('%Y-%m')
    result=pd.DataFrame(index=frame.index,columns=['prior_p','prior_as_of','prior_label_end_max'])
    audit=[]
    for month in sorted(months.unique()):
        at=pd.Timestamp(month+'-01T00:00:00Z')-pd.Timedelta(microseconds=1)
        train=frame[end<at];validation=frame[months==month]
        valid=covered(train)
        fitted=bool(valid.any() and set(train.loc[valid,'y'])=={0,1})
        if fitted:
            claim('monthly_'+month)
            model=model_factory().fit(train,at)
        else:
            model=VrsScale();model.theta_=1.;model.cutoff_=at.isoformat()
        p=model.predict(validation,np.full(len(validation),.5))
        last=end.loc[train.index].max().isoformat() if len(train) else None
        result.loc[validation.index,'prior_p']=p
        result.loc[validation.index,'prior_as_of']=at.isoformat()
        result.loc[validation.index,'prior_label_end_max']=last
        audit.append(dict(month=month,cutoff=at.isoformat(),fitted=fitted,theta=float(model.theta_),
            train_ids=train.id.astype(int).tolist(),validation_ids=validation.id.astype(int).tolist(),
            label_end_max=last,covered_train_rows=int(valid.sum())))
    result['prior_p']=result.prior_p.astype(float)
    return result,audit


class VrsResidual:
    """Fixed CatBoost logit correction; baseline is never fit on its own labels."""
    def matrix(self,frame):
        return pd.concat([self.base_.transform(frame),vrs_matrix(frame),player_matrix(frame,'swing')],axis=1)

    def fit(self,frame,cutoff):
        at=pd.Timestamp(cutoff)
        ends=pd.to_datetime(frame.end,utc=True,format='ISO8601')
        starts=pd.to_datetime(frame.start,utc=True,format='ISO8601')
        prior_at=pd.to_datetime(frame.prior_as_of,utc=True,format='ISO8601')
        prior_end=pd.to_datetime(frame.prior_label_end_max,utc=True,format='ISO8601')
        p=probabilities(frame.prior_p,len(frame))
        if (at.tzinfo is None or frame.id.duplicated().any() or not frame.y.isin([0,1]).all()
                or ends.isna().any() or starts.isna().any() or (ends>=at).any() or (ends<=starts).any()
                or prior_at.isna().any() or (prior_at>=starts).any() or (prior_at>=at).any()
                or (prior_end.notna()&(prior_end>=prior_at)).any()):
            raise ValueError('Invalid residual training labels/cutoff or leaked prior')
        mask=covered(frame);train=frame.loc[mask]
        if set(train.y)!={0,1}:raise ValueError('Need both covered training labels')
        self.base_=NativeFeatures('rich').fit(train)
        values=pd.concat([self.matrix(train),self.matrix(swap_rich(train))],ignore_index=True)
        weights=np.where(train.tier.isin(['S','A','B']),1.,.25)
        base=logit(np.clip(p[mask],1e-6,1-1e-6))
        from catboost import CatBoostClassifier, Pool
        self.estimator_=CatBoostClassifier(iterations=150,depth=2,learning_rate=.04,l2_leaf_reg=10,
            loss_function='Logloss',random_seed=42,thread_count=2,verbose=False,allow_writing_files=False,
            boost_from_average=False)
        self.estimator_.fit(Pool(values,label=np.r_[train.y,1-train.y],
            weight=np.r_[weights,weights]*.5,baseline=np.r_[base,-base]))
        self.fit_rows_=len(train);self.cutoff_=at.isoformat();self.target_unit_='series'
        self.training_ids_=train.id.astype(int).tolist()
        return self

    def predict(self,frame,prior,fallback):
        p=probabilities(prior,len(frame));result=probabilities(fallback,len(frame)).copy()
        mask=covered(frame)
        # Validate all input groups even where the output must fall back.
        x=self.matrix(frame);reverse=self.matrix(swap_rich(frame))
        if mask.any():
            a=self.estimator_.predict(x.loc[mask],prediction_type='RawFormulaVal')
            b=self.estimator_.predict(reverse.loc[mask],prediction_type='RawFormulaVal')
            result[mask]=symmetric_offset(a,b,p[mask])
        return result


def latent_map_probability(frame, theta, fallback):
    """A BO-majority model's underlying single-map strength, independent of BO."""
    vrs_matrix(frame)
    if not np.isfinite(theta) or theta<0:raise ValueError('Invalid VRS strength coefficient')
    result=probabilities(fallback,len(frame)).copy()
    delta=(frame.vrs_points_a-frame.vrs_points_b).to_numpy(float)/400
    mask=np.isfinite(delta)
    result[mask]=expit(float(theta)*delta[mask])
    return result


def purge_map_strength_history(frame, targets, cutoff):
    at=pd.Timestamp(cutoff)
    if at.tzinfo is None:raise ValueError('Aware map cutoff required')
    before=frame[pd.to_datetime(frame.end,utc=True,format='ISO8601')<at]
    parents={r['series_id'] for r in targets}
    pairs={}
    for row in targets:
        pairs.setdefault(frozenset((row['team_a'],row['team_b'])),[]).append(pd.Timestamp(row['start']))
    removed=[]
    for row in before.to_dict('records'):
        same_pair=pairs.get(frozenset((row['ca'],row['cb'])),[])
        near=any(abs(pd.Timestamp(row['start'])-time)<=pd.Timedelta(hours=3) for time in same_pair)
        if row['parent'] in parents or near:removed.append(int(row['id']))
    return before[~before.id.isin(removed)].copy(),removed

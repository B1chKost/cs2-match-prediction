"""Versioned native-NaN side features; no production import or registration."""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from cs2_predictor.features import FeatureState,elo_probability
from cs2_predictor.symmetric import RAW_COLUMNS,PAIRS,validate_frame
from scripts.baseline_research_models import ResearchFeatures

EXTRA=['history_total','rating','uncertainty','ewma_form','opponent_residual']


def swap_rich(frame):
    reverse=frame.copy()
    for c in frame:
        if c.endswith('_a') and c[:-1]+'b' in frame:
            reverse[c]=frame[c[:-1]+'b']
            reverse[c[:-1]+'b']=frame[c]
    for c in ('elo_diff','bt_logit'):
        if c in frame:
            reverse[c]=-frame[c]
    if 'y' in frame:
        reverse['y']=1-frame.y
    return reverse


class NativeFeatures:
    def __init__(self,kind='raw'):
        self.kind=kind

    def fit(self,frame):
        if self.kind=='control':
            self.control_=ResearchFeatures('context').fit(frame)
        self.columns_=self.transform(frame).columns.tolist()
        return self

    def transform(self,frame):
        validate_frame(frame)
        if self.kind=='control':
            return self.control_.transform(frame)
        columns=RAW_COLUMNS+['history_count']
        pairs=list(PAIRS)+['h2h']
        if self.kind in ('rich','rich_bt'):
            columns+= [p+'_'+s for p in EXTRA for s in ('a','b')]
            pairs+=EXTRA
        if self.kind=='rich_bt':
            columns+=['bt_logit','bt_support_a','bt_support_b']
            pairs+=['bt_support']
        values=frame[columns].astype(float).copy()
        if np.isinf(values.to_numpy()).any():
            raise ValueError('Infinite native input')
        if not (values.best_of.isna()|values.best_of.isin([1,3,5])).all():
            raise ValueError('Invalid best_of')
        for c in RAW_COLUMNS:
            if c.endswith(('_a','_b')) and values[c].eq(-999).any():
                raise ValueError('Legacy sentinel must be adapted')
        derived={}
        for p in pairs:
            a,b=values[p+'_a'],values[p+'_b']
            derived[p+'_diff']=a-b
            derived[p+'_sum']=a+b
            derived[p+'_missing_a']=a.isna().astype(float)
            derived[p+'_missing_b']=b.isna().astype(float)
        return pd.concat([values,pd.DataFrame(derived,index=frame.index)],axis=1)


def rich_replay(records):
    matches=[SimpleNamespace(**r) for r in records]
    state=FeatureState()
    residuals=defaultdict(list)
    events=[(pd.Timestamp(m.start),0,m.id,m) for m in matches]+[(pd.Timestamp(m.end),1,m.id,m) for m in matches]
    snapshots,rows={},[]
    for at,kind,_,m in sorted(events,key=lambda x:x[:3]):
        if kind==1:
            a,b=snapshots[m.id]
            residual=int(m.winner==m.team_a)-elo_probability(a,b)
            residuals[m.team_a].append((at,residual))
            residuals[m.team_b].append((at,-residual))
            state.update(m,snapshots[m.id])
            continue
        snapshots[m.id]=(state.ratings[m.team_a],state.ratings[m.team_b])
        values,count=state.features(m)
        for side,team in (('a',m.team_a),('b',m.team_b)):
            history=state.history[team]
            n=len(history)
            weights=np.array([np.exp(-(at-r.end).total_seconds()/86400/90) for r in history[-50:]])
            form=(float(np.dot(weights,[r.win for r in history[-50:]]))+1)/(weights.sum()+2)
            recent=residuals[team][-50:]
            rw=np.array([np.exp(-(at-t).total_seconds()/86400/90) for t,_ in recent])
            values.update({f'history_total_{side}':n,f'rating_{side}':state.ratings[team],
                f'uncertainty_{side}':400/np.sqrt(n+1),f'ewma_form_{side}':form,
                f'opponent_residual_{side}':float(np.dot(rw,[r for _,r in recent])/(rw.sum()+2))})
        rows.append(dict(id=m.id,start=m.start,end=m.end,y=int(m.winner==m.team_a),history_count=count,**values))
    return pd.DataFrame(rows)


def convex_weights(x,y,prior):
    x,y,prior=np.asarray(x,float),np.asarray(y,float),np.asarray(prior,float)
    if x.ndim!=2 or len(y)!=len(x) or x.shape[1]!=len(prior) or not np.isfinite(x).all() or not np.isin(y,[0,1]).all():
        raise ValueError('Invalid past OOF probabilities')
    def objective(w):
        p=np.clip(x@w,1e-6,1-1e-6)
        return float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))+.05*np.sum((w-prior)**2))
    result=minimize(objective,prior,method='SLSQP',bounds=[(0,1)]*len(prior),
                    constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],options={'ftol':1e-12,'maxiter':200})
    if not result.success:
        raise RuntimeError('Convex meta optimizer failed')
    return result.x/result.x.sum()


class NativeCatBoost:
    input_schema='native-cb-history-v1'

    def __init__(self,spec):
        self.spec=dict(spec)

    def fit(self,frame,cutoff):
        from catboost import CatBoostClassifier
        at=pd.Timestamp(cutoff)
        if at.tzinfo is None or (pd.to_datetime(frame.end,utc=True,format='ISO8601')>=at).any():
            raise ValueError('Training cutoff violated')
        if set(frame.y)!={0,1}:
            raise ValueError('Require binary labels')
        self.features_=NativeFeatures(self.spec['features']).fit(frame)
        x=self.features_.transform(frame)
        q=self.features_.transform(swap_rich(frame))
        y=frame.y.to_numpy(int)
        weights=np.ones(len(frame))
        if self.spec.get('decay90'):
            age=(at-pd.to_datetime(frame.start,utc=True,format='ISO8601')).dt.total_seconds()/86400
            weights=np.exp(-age.to_numpy()/90)
            weights/=weights.mean()
        weights*=np.where(frame.tier.isin(['S','A','B']),1.,self.spec['low_weight'])
        self.weight_sum_=float(weights.sum())
        self.cutoff_=at.isoformat()
        self.estimator_=CatBoostClassifier(iterations=200 if self.spec['depth']==3 else 150,depth=self.spec['depth'],
            learning_rate=.04,l2_leaf_reg=10,loss_function='Logloss',random_seed=42,thread_count=2,
            verbose=False,allow_writing_files=False)
        self.estimator_.fit(pd.concat([x,q],ignore_index=True),np.r_[y,1-y],sample_weight=np.r_[weights,weights]*.5)
        return self

    def predict(self,frame):
        a=self.estimator_.predict_proba(self.features_.transform(frame))[:,1]
        b=self.estimator_.predict_proba(self.features_.transform(swap_rich(frame)))[:,1]
        return np.clip((a+1-b)/2,.01,.99)

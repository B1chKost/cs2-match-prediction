"""Importable, serializable research-only team-network model."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,vstack


def team_matrix(frame,vocabulary):
    lookup={team:i for i,team in enumerate(vocabulary)}
    rows,cols,values=[],[],[]
    for side,sign in (('team_a',1.),('team_b',-1.)):
        for row,team in enumerate(frame[side]):
            if team in lookup:
                rows.append(row)
                cols.append(lookup[team])
                values.append(sign)
    return csr_matrix((values,(rows,cols)),shape=(len(frame),len(vocabulary)))


class TeamStrengthModel:
    def __init__(self,C=1.,decay90=False):
        self.C,self.decay90=C,decay90

    def fit(self,frame,cutoff):
        from sklearn.linear_model import LogisticRegression
        cutoff=pd.Timestamp(cutoff)
        if cutoff.tzinfo is None or (pd.to_datetime(frame.end,utc=True,format='ISO8601')>=cutoff).any():
            raise ValueError('Invalid training cutoff')
        if set(frame.y)!={0,1}:
            raise ValueError('Require binary labels and both classes')
        self.teams_=sorted(set(frame.team_a)|set(frame.team_b))
        x=team_matrix(frame,self.teams_)
        y=frame.y.to_numpy(int)
        weights=np.ones(len(frame))
        if self.decay90:
            days=(cutoff-pd.to_datetime(frame.start,utc=True,format='ISO8601')).dt.total_seconds()/86400
            weights=np.exp(-days.to_numpy()/90)
            weights/=weights.mean()
        self.estimator_=LogisticRegression(C=self.C,fit_intercept=False,max_iter=1000,random_state=42)
        self.estimator_.fit(vstack([x,-x]),np.r_[y,1-y],sample_weight=np.r_[weights,weights]*.5)
        self.cutoff_=cutoff.isoformat()
        return self

    def predict(self,frame):
        return self.estimator_.predict_proba(team_matrix(frame,self.teams_))[:,1]

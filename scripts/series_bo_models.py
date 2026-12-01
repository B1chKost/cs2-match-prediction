"""Series-target strength likelihood, isolated from production models."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import vstack

from scripts.team_strength_models import team_matrix


def majority_link(z, bo):
    z,bo=np.asarray(z,float),np.asarray(bo,float)
    if z.shape!=bo.shape or not np.isfinite(z).all() or not np.isin(bo,[1,3,5]).all():
        raise ValueError('Require finite strength and known BO1/3/5')
    p=expit(z);small=expit(-np.abs(z))
    # Compute the smaller tail directly, avoiding cancellation for strong teams.
    tail=np.where(bo==1,small,np.where(bo==3,small**2*(3-2*small),small**3*(10-15*small+6*small**2)))
    probability=np.where(z>0,1-tail,tail)
    multiplier=np.where(bo==1,1.,np.where(bo==3,6*p*(1-p),30*p*p*(1-p)**2))
    return probability,multiplier*p*(1-p)


def objective_gradient(coefficients, matrix, labels, best_of, weights, C=1.):
    if C<=0:raise ValueError('Require positive regularization C')
    q,derivative=majority_link(matrix@coefficients,best_of)
    clipped=np.clip(q,1e-12,1-1e-12)
    loss=-np.sum(weights*(labels*np.log(clipped)+(1-labels)*np.log1p(-clipped)))
    slope=weights*(clipped-labels)*derivative/(clipped*(1-clipped))
    slope[(q<=1e-12)|(q>=1-1e-12)]=0.
    return float(loss+.5*np.dot(coefficients,coefficients)/C), np.asarray(matrix.T@slope).ravel()+coefficients/C


class BoTeamModel:
    def __init__(self,C=1.):self.C=C

    def fit(self,frame,cutoff):
        at=pd.Timestamp(cutoff)
        if at.tzinfo is None or (pd.to_datetime(frame.end,utc=True,format='ISO8601')>=at).any():
            raise ValueError('Invalid training cutoff')
        if set(frame.y)!={0,1}:raise ValueError('Require binary labels')
        bo=frame.best_of.to_numpy(float)
        majority_link(np.zeros(len(bo)),bo)
        self.teams_=sorted(set(frame.team_a)|set(frame.team_b))
        x=team_matrix(frame,self.teams_)
        y=frame.y.to_numpy(int)
        x=vstack([x,-x]);y=np.r_[y,1-y];bo=np.r_[bo,bo]
        weights=np.full(len(y),.5)
        result=minimize(objective_gradient,np.zeros(len(self.teams_)),args=(x,y,bo,weights,self.C),
            jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12,'gtol':1e-7})
        if not result.success:raise RuntimeError('Series BO optimization failed: '+str(result.message))
        self.coefficients_=result.x
        self.cutoff_=at.isoformat();self.target_unit_='series';self.optimization_iterations_=int(result.nit)
        return self

    def predict(self,frame):
        q,_=majority_link(team_matrix(frame,self.teams_)@self.coefficients_,frame.best_of.to_numpy(float))
        return q

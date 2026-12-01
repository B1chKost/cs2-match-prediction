import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.optimize import check_grad

from scripts.series_bo_models import majority_link, objective_gradient, BoTeamModel


@pytest.mark.fast
def test_majority_link_is_series_probability_with_swap_and_bo_effect():
    z=np.log(np.array([.7,.7,.7])/.3)
    p,d=majority_link(z,np.array([1,3,5]))
    np.testing.assert_allclose(p,[.7,.784,.83692],atol=1e-12)
    assert (d>0).all()
    reverse,_=majority_link(-z,np.array([1,3,5]))
    np.testing.assert_allclose(p+reverse,1.,atol=1e-12)
    with pytest.raises(ValueError,match='BO'):
        majority_link(np.array([0.]),np.array([np.nan]))


@pytest.mark.fast
def test_series_majority_likelihood_gradient_matches_finite_difference():
    x=csr_matrix([[1.,-1.,0.],[0.,1.,-1.],[-1.,0.,1.],[1.,-1.,0.]])
    y=np.array([1,0,1,0]);bo=np.array([1,3,5,3]);weights=np.array([1.,.5,.3,1.])
    theta=np.array([.3,-.2,.1])
    objective=lambda v:objective_gradient(v,x,y,bo,weights)[0]
    gradient=lambda v:objective_gradient(v,x,y,bo,weights)[1]
    assert check_grad(objective,gradient,theta)<1e-5


@pytest.mark.integration
def test_series_bo_model_synthetic_cutoff_cold_symmetry_and_reload(tmp_path):
    import joblib
    import pandas as pd
    rows=pd.DataFrame(dict(team_a=[1,2,1,3]*6,team_b=[2,3,3,2]*6,y=[1,0,1,0]*6,
        best_of=[1,3,5,3]*6,start=['2026-01-01T00:00Z']*24,end=['2026-01-01T01:00Z']*24))
    model=BoTeamModel().fit(rows,'2026-01-02T00:00Z')
    p=model.predict(rows)
    np.testing.assert_allclose(p+model.predict(rows.assign(team_a=rows.team_b,team_b=rows.team_a)),1,atol=1e-12)
    np.testing.assert_allclose(model.predict(rows.assign(team_a=-1,team_b=-2)),.5,atol=1e-12)
    path=tmp_path/'bo.joblib';joblib.dump(model,path)
    np.testing.assert_array_equal(p,joblib.load(path).predict(rows))
    with pytest.raises(ValueError,match='cutoff'):
        model.fit(rows,'2026-01-01T00:30Z')

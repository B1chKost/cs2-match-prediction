from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from scripts.native_baseline_models import swap_rich
from scripts.vrs_residual_models import (
    VrsResidual, monthly_priors, symmetric_offset, latent_map_probability,
    purge_map_strength_history,
)
from test_vrs_strength import data


@pytest.mark.fast
def test_zero_residual_preserves_prior_and_reverse_is_complement():
    prior=np.array([.2,.5,.86])
    np.testing.assert_allclose(symmetric_offset(np.zeros(3),np.zeros(3),prior),prior,atol=1e-15)
    a=np.array([.4,-.1,.2]);b=np.array([-.3,.7,.8])
    np.testing.assert_allclose(symmetric_offset(a,b,prior)+symmetric_offset(b,a,1-prior),1,atol=1e-15)
    with pytest.raises(ValueError):symmetric_offset(a,b,[np.nan,.5,.5])
    with pytest.raises(ValueError):symmetric_offset(a,b,[.2,.5,1.1])


@pytest.mark.fast
def test_monthly_priors_cannot_observe_own_or_later_month_labels():
    class Scale:
        def fit(self,frame,cutoff):
            self.theta_=1+float(frame.y.mean());self.cutoff_=pd.Timestamp(cutoff).isoformat();return self
        def predict(self,frame,fallback):return np.full(len(frame),expit(self.theta_))
    f=data().iloc[:4].copy()
    f['start']=['2026-01-15T00:00Z','2026-01-16T00:00Z','2026-02-04T00:00Z','2026-03-04T00:00Z']
    f['end']=pd.to_datetime(f.start,utc=True)+pd.Timedelta(hours=2)
    f['y']=[0,1,0,1]
    claimed=[]
    a,audit=monthly_priors(f,model_factory=Scale,claim=lambda key:claimed.append(key))
    changed=f.copy();changed.loc[changed.index[-1],'y']=0
    b,_=monthly_priors(changed,model_factory=Scale,claim=lambda key:None)
    pd.testing.assert_frame_equal(a,b)
    assert len(claimed)==2 and len(audit)==3
    assert (pd.to_datetime(a.prior_as_of,utc=True)<pd.to_datetime(f.start,utc=True)).all()
    for row in a.to_dict('records'):
        if row['prior_label_end_max']:
            assert pd.Timestamp(row['prior_label_end_max'])<pd.Timestamp(row['prior_as_of'])
    # A label ending at the new monthly cutoff is unavailable, including a crossing series.
    crossing=f.iloc[:1].copy();crossing['id']=999;crossing['end']='2026-01-31T23:59:59.999999Z'
    c,caudit=monthly_priors(pd.concat([f,crossing],ignore_index=True),model_factory=Scale,claim=lambda key:None)
    feb=next(x for x in caudit if x['month']=='2026-02')
    assert 999 not in feb['train_ids']


def with_priors():
    f=data().copy()
    f['prior_p']=.62;f['prior_as_of']='2025-12-31T23:59:59.999999Z'
    f['prior_label_end_max']='2025-12-30T00:00Z'
    return f


@pytest.mark.fast
@pytest.mark.parametrize('updates',[
    {'prior_as_of':'2026-02-01T00:00Z'},
    {'prior_label_end_max':'2025-12-31T23:59:59.999999Z'},
    {'end':'2026-02-01T00:00Z'},
    {'prior_p':np.nan},
])
def test_residual_rejects_leaked_prior_or_invalid_training_before_classifier(updates):
    with pytest.raises(ValueError):VrsResidual().fit(with_priors().assign(**updates),'2026-02-01T00:00Z')


@pytest.mark.integration
def test_residual_real_fit_swap_unknown_schema_and_reload(tmp_path):
    f=with_priors();model=VrsResidual().fit(f,'2026-02-01T00:00Z')
    assert model.target_unit_=='series' and model.fit_rows_==len(f)
    for bo in (1,3,5):
        probe=f.assign(best_of=bo);prior=np.full(len(f),.67);fallback=np.full(len(f),.56)
        p=model.predict(probe,prior,fallback)
        np.testing.assert_allclose(p+model.predict(swap_rich(probe),1-prior,1-fallback),1,atol=1e-12)
    path=tmp_path/'residual.joblib';joblib.dump(model,path)
    np.testing.assert_array_equal(p,joblib.load(path).predict(probe,prior,fallback))
    np.testing.assert_array_equal(p,model.predict(probe[probe.columns[::-1]],prior,fallback))
    for changes in ({'best_of':np.nan},{'vrs_points_a':np.nan}):
        np.testing.assert_array_equal(model.predict(probe.assign(**changes),prior,fallback),fallback)
    with pytest.raises(ValueError):model.predict(probe.assign(player_swing_mean_a=np.inf),prior,fallback)
    with pytest.raises(ValueError):model.predict(probe.assign(vrs_schema='wrong'),prior,fallback)
    assert 'prior_p' not in model.estimator_.feature_names_


@pytest.mark.fast
def test_vrs_map_prior_is_latent_map_probability_not_series_probability():
    f=data();fallback=np.full(len(f),.57)
    for bo in (1,3,5,np.nan):
        x=f.assign(best_of=bo)
        p=latent_map_probability(x,2.,fallback)
        np.testing.assert_allclose(p,expit(2.))
        np.testing.assert_allclose(p+latent_map_probability(swap_rich(x),2.,1-fallback),1,atol=1e-12)
    np.testing.assert_array_equal(latent_map_probability(f.assign(vrs_points_a=np.nan),2.,fallback),fallback)
    with pytest.raises(ValueError):latent_map_probability(f.assign(vrs_points_a=np.inf),2.,fallback)


@pytest.mark.fast
def test_map_strength_training_purges_parent_alias_and_same_pair_clock_offset():
    f=pd.DataFrame([
        dict(id=1,start='2026-06-14T23:00Z',end='2026-06-14T23:50Z',ca='A',cb='B',parent='rlin:one'),
        dict(id=2,start='2026-06-14T23:30Z',end='2026-06-14T23:55Z',ca='B',cb='A',parent='pandascore:two'),
        dict(id=3,start='2026-06-13T00:00Z',end='2026-06-13T02:00Z',ca='A',cb='B',parent='other'),
        dict(id=4,start='2026-06-15T00:00Z',end='2026-06-15T02:00Z',ca='C',cb='D',parent='future'),
    ])
    targets=[dict(series_id='rlin:one',team_a='A',team_b='B',start='2026-06-15T01:00Z')]
    train,removed=purge_map_strength_history(f,targets,'2026-06-15T00:00Z')
    assert train.id.tolist()==[3] and set(removed)=={1,2}
    assert f.id.tolist()==[1,2,3,4]

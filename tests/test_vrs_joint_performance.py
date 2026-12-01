import joblib
import numpy as np
import pytest

from scripts.native_baseline_models import swap_rich
from scripts.vrs_joint_performance import PERFORMANCE, pair_differences, training_scales, objective_gradient, JointPerformance
from scripts.vrs_strength_models import VrsScale
from test_vrs_strength import data


@pytest.mark.fast
def test_performance_matrix_is_odd_and_missing_pairs_contribute_zero():
    frame=data().copy()
    for index,key in enumerate(PERFORMANCE):
        frame[key+'_a']=index+1.;frame[key+'_b']=index/2.
    values=pair_differences(frame)
    np.testing.assert_array_equal(pair_differences(swap_rich(frame)),-values)
    frame.loc[frame.index[0],PERFORMANCE[0]+'_a']=np.nan
    assert pair_differences(frame)[0,0]==0 and pair_differences(frame)[1,0]!=0
    altered=frame.assign(history_count=99999,count30_a=100000,uncertainty_a=np.nan,rest_b=10000)
    np.testing.assert_array_equal(pair_differences(altered),pair_differences(frame))
    with pytest.raises(ValueError):pair_differences(frame.assign(player_adr_mean_a=np.inf))
    with pytest.raises(ValueError):pair_differences(frame.assign(player_schema='bad'))


@pytest.mark.fast
def test_scales_use_only_observed_training_pairs_and_preserve_zero_missing():
    frame=data().iloc[:2].copy()
    for key in PERFORMANCE:frame[key+'_a']=[3.,np.nan];frame[key+'_b']=[1.,100.]
    scales=training_scales(frame)
    np.testing.assert_array_equal(scales,np.full(len(PERFORMANCE),2.))
    assert np.all(pair_differences(frame)[1]==0)
    other=frame.copy();other.loc[other.index[1],PERFORMANCE[0]+'_b']=1e12
    np.testing.assert_array_equal(training_scales(other),scales)


@pytest.mark.fast
def test_joint_gradient_matches_finite_differences_and_swap_likelihood():
    rng=np.random.default_rng(99);x=rng.normal(size=(18,7));y=np.tile([0.,1.],9)
    bo=np.tile([1.,3.,5.],6);w=np.where(np.arange(18)%4==0,.25,1.)
    coef=np.array([.8,.1,-.2,.02,.03,-.04,.09])
    loss,gradient=objective_gradient(coef,x,y,bo,w)
    eps=1e-6;numeric=[]
    for k in range(len(coef)):
        delta=np.zeros(len(coef));delta[k]=eps
        numeric.append((objective_gradient(coef+delta,x,y,bo,w)[0]-objective_gradient(coef-delta,x,y,bo,w)[0])/(2*eps))
    np.testing.assert_allclose(gradient,numeric,atol=2e-8,rtol=2e-7)
    reverse,reverse_gradient=objective_gradient(coef,-x,1-y,bo,w)
    np.testing.assert_allclose(loss,reverse,atol=1e-12)
    np.testing.assert_allclose(gradient,reverse_gradient,atol=1e-12)


@pytest.mark.fast
def test_training_rejects_cutoff_and_identity_errors_before_optimizer():
    f=data()
    with pytest.raises(ValueError):JointPerformance().fit(f.assign(end='2026-02-01T00:00Z'),'2026-02-01T00:00Z')
    with pytest.raises(ValueError):JointPerformance().fit(f.assign(id=1),'2026-02-01T00:00Z')
    with pytest.raises(ValueError):JointPerformance().fit(f.assign(y=2),'2026-02-01T00:00Z')


@pytest.mark.fast
def test_zero_performance_coefficients_reproduce_existing_vrs_probability():
    frame=data();fallback=np.full(len(frame),.61)
    joint=JointPerformance();joint.scales_=np.ones(len(PERFORMANCE));joint.coefficients_=np.r_[.8,np.zeros(len(PERFORMANCE))]
    scalar=VrsScale();scalar.theta_=.8
    for bo in (1,3,5):
        probe=frame.assign(best_of=bo)
        np.testing.assert_array_equal(joint.predict(probe,fallback),scalar.predict(probe,fallback))


@pytest.mark.integration
def test_joint_real_fit_swap_bo_missing_inference_schema_and_reload(tmp_path):
    f=data().copy()
    for index,key in enumerate(PERFORMANCE):
        f[key+'_a']=np.where(f.y==1,index+1.,0.);f[key+'_b']=.1
    model=JointPerformance().fit(f,'2026-02-01T00:00Z')
    assert model.target_unit_=='series' and model.fit_rows_==len(f) and len(model.coefficients_)==7
    scales=model.scales_.copy();fallback=np.full(len(f),.61)
    for bo in (1,3,5):
        probe=f.assign(best_of=bo);p=model.predict(probe,fallback)
        np.testing.assert_allclose(p+model.predict(swap_rich(probe),1-fallback),1,atol=1e-12)
    np.testing.assert_array_equal(model.predict(f.assign(best_of=np.nan),fallback),fallback)
    np.testing.assert_array_equal(model.predict(f.assign(vrs_points_a=np.nan),fallback),fallback)
    cold=f.copy()
    for key in PERFORMANCE:cold[key+'_a']=cold[key+'_b']=np.nan
    assert np.isfinite(model.predict(cold,fallback)).all()
    changed=f.copy();changed[PERFORMANCE[0]+'_a']=1e7;model.predict(changed,fallback)
    np.testing.assert_array_equal(model.scales_,scales)
    np.testing.assert_array_equal(model.predict(f,fallback),model.predict(f[f.columns[::-1]],fallback))
    with pytest.raises(ValueError):model.predict(f.assign(vrs_points_b=np.inf),fallback)
    path=tmp_path/'joint.joblib';joblib.dump(model,path)
    np.testing.assert_array_equal(model.predict(f,fallback),joblib.load(path).predict(f,fallback))

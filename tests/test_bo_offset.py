from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit,logit

from cs2_predictor.symmetric import RAW_COLUMNS
from scripts.native_baseline_models import EXTRA,swap_rich
from scripts.bo_offset_models import attach_prior,OffsetCatBoost


class ConstantBO:
    cutoff_='2026-01-02T00:00Z'
    def predict(self,frame):return np.full(len(frame),.8)


def sample():
    f=pd.DataFrame({c:np.full(100,np.nan) for c in RAW_COLUMNS})
    f=f.assign(id=np.arange(100),elo_diff=100.,best_of=3,history_count=20,team_a=1,team_b=2,
        start='2026-01-03T00:00Z',end='2026-01-03T02:00Z',y=np.tile([1]*8+[0]*2,10),tier='S')
    for k in EXTRA:f[k+'_a']=f[k+'_b']=20.
    f['bt_logit']=logit(.8);f['bt_support_a']=f['bt_support_b']=20.
    f['prior_cutoff']='2026-01-02T00:00Z';f['prior_schema']='bo-offset-prior-v1'
    return f


@pytest.mark.fast
def test_prior_requires_strict_earlier_cutoff_and_matching_rows():
    frame=sample().iloc[:2].copy()
    past=pd.DataFrame([dict(team_a=1,team_b=2,end='2026-01-01T01:00Z')])
    result=attach_prior(frame,frame,ConstantBO(),past)
    assert (result.bt_support_a==1).all() and (result.bt_support_b==1).all()
    assert result.prior_schema.eq('bo-offset-prior-v1').all()
    with pytest.raises(ValueError):attach_prior(frame.assign(start='2026-01-02T00:00Z'),frame,ConstantBO(),past)
    with pytest.raises(ValueError):attach_prior(frame,frame.assign(id=[99,98]),ConstantBO(),past)
    with pytest.raises(ValueError):attach_prior(frame,frame,ConstantBO(),past.assign(end='2026-01-02T00:00Z'))


@pytest.mark.integration
def test_offset_retains_prior_and_is_symmetric_reloadable_and_cold_neutral(tmp_path):
    frame=sample();model=OffsetCatBoost().fit(frame,'2026-02-01T00:00Z')
    assert np.max(np.abs(model.predict(frame)-.8))<.05
    for bo in (1,3,5):
        probe=frame.assign(best_of=bo)
        np.testing.assert_allclose(model.predict(probe)+model.predict(swap_rich(probe)),1,atol=1e-12)
    residual=model.estimator_.predict(model.features_.transform(frame),prediction_type='RawFormulaVal')
    reverse=swap_rich(frame)
    residual_reverse=model.estimator_.predict(model.features_.transform(reverse),prediction_type='RawFormulaVal')
    expected=(expit(frame.bt_logit+residual)+1-expit(reverse.bt_logit+residual_reverse))/2
    np.testing.assert_allclose(model.predict(frame),expected,atol=1e-12)
    path=tmp_path/'offset.joblib';joblib.dump(model,path)
    np.testing.assert_array_equal(model.predict(frame),joblib.load(path).predict(frame))
    np.testing.assert_array_equal(model.predict(frame),model.predict(frame[frame.columns[::-1]]))
    cold=frame.copy();cold[RAW_COLUMNS]=np.nan;cold['history_count']=0;cold['bt_logit']=0
    for k in EXTRA+['bt_support']:cold[k+'_a']=cold[k+'_b']=0
    np.testing.assert_allclose(model.predict(cold),.5,atol=1e-12)
    with pytest.raises(ValueError):model.predict(frame.assign(bt_logit=np.inf))
    with pytest.raises(ValueError):model.predict(frame.assign(prior_schema='old-BT-features'))
    with pytest.raises(ValueError):OffsetCatBoost().fit(frame.assign(prior_cutoff=frame.start),'2026-02-01T00:00Z')

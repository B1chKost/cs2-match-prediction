import io
from pathlib import Path

from hypothesis import given,settings,strategies as st
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from cs2_predictor.artifacts import save_inference
from cs2_predictor.modeling import predict_frame
from cs2_predictor.symmetric import RAW_COLUMNS,swap_frame
from cs2_predictor.symmetric_v3 import SymmetricFeaturesV3,SymmetricBaselineClassifierV3,from_legacy_sentinels,V3_SCHEMA

pytestmark=pytest.mark.fast
FIX=Path(__file__).parent/'fixtures/continuous'


class ToyEstimator:
    classes_=np.array([0,1])
    def predict_proba(self,X):
        values=np.asarray(X)
        p=1/(1+np.exp(-(.2+.001*values[:,0]+.1*values[:,1])))
        return np.column_stack([1-p,p])


def toy_model(frame,kind):
    model=SymmetricBaselineClassifierV3(kind)
    model.features_=SymmetricFeaturesV3().fit(frame[RAW_COLUMNS])
    values=model.features_.transform(frame[RAW_COLUMNS])
    model.scaler_=StandardScaler(with_mean=False).fit(pd.concat([values,-values],ignore_index=True)) if kind=='logistic' else None
    model.estimator_,model.classes_=ToyEstimator(),np.array([0,1])
    return model


def history():
    return pd.read_csv(FIX/'history.csv',float_precision='round_trip')


@pytest.mark.parametrize('elo',[-999.,999.,np.nan,-200.,0.,200.])
@pytest.mark.parametrize('bo',[1,3,5,np.nan])
def test_v3_native_missing_signed_elo_and_bo(elo,bo):
    frame=history().iloc[:12].assign(elo_diff=elo,best_of=bo)
    prep=SymmetricFeaturesV3().fit(frame)
    reverse=swap_frame(frame,legacy_elo_sentinel=False)
    np.testing.assert_allclose(prep.transform(reverse),-prep.transform(frame),atol=1e-12)
    pd.testing.assert_frame_equal(swap_frame(reverse,legacy_elo_sentinel=False),frame)
    for kind in ('logistic','catboost'):
        model=toy_model(frame,kind)
        p=predict_frame(model,frame,RAW_COLUMNS)
        q=predict_frame(model,reverse,RAW_COLUMNS)
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        np.testing.assert_allclose(p+q,1,atol=1e-12,rtol=0)


def test_v3_train_only_imputation_fixed_indicators_schema_and_legacy_adapter():
    train=history().iloc[:30].copy()
    train['rest_a'],train['rest_b']=1.,3.
    prep=SymmetricFeaturesV3().fit(train)
    assert prep.medians_['rest']==2.
    probe=train.iloc[:2].copy()
    probe.loc[probe.index[0],'rest_a']=np.nan
    probe.loc[probe.index[1],'rest_a']=np.nan
    probe.loc[probe.index[1],'rest_b']=np.nan
    out=prep.transform(probe)
    assert list(out.rest_missing_diff)==[1.,0.]
    assert list(out.rest_diff)==[-1.,0.]
    assert prep.medians_['rest']==2.
    pd.testing.assert_frame_equal(out,prep.transform(probe[probe.columns[::-1]]))
    assert not any('h2h' in c or c=='best_of' for c in out)
    legacy=probe.fillna(-999)
    with pytest.raises(ValueError,match='legacy'):
        prep.transform(legacy)
    pd.testing.assert_frame_equal(prep.transform(from_legacy_sentinels(legacy)),out)
    with pytest.raises(ValueError,match='Infinite'):
        prep.transform(probe.assign(rest_a=np.inf))
    with pytest.raises(ValueError,match='Missing'):
        prep.transform(probe.drop(columns='wr5_a'))


@pytest.mark.parametrize('bo',[1,3,5])
def test_v3_all_history_odd_features_and_no_common_side_shift(bo):
    frame=history().assign(best_of=bo)
    prep=SymmetricFeaturesV3().fit(frame.iloc[:521])
    np.testing.assert_allclose(prep.transform(swap_frame(frame,legacy_elo_sentinel=False)),-prep.transform(frame),atol=1e-12)
    for kind in ('logistic','catboost'):
        model=toy_model(frame.iloc[:521],kind)
        np.testing.assert_allclose(model.predict_proba(frame)[:,1]+model.predict_proba(swap_frame(frame,legacy_elo_sentinel=False))[:,1],1,atol=1e-12)
        equal=frame.assign(elo_diff=0).copy()
        for c in RAW_COLUMNS:
            if c.endswith('_a'):
                equal[c[:-1]+'b']=equal[c]
        np.testing.assert_allclose(model.predict_proba(equal)[:,1],.5,atol=1e-12)


def test_v3_artifact_schema_pipeline_and_serialization(tmp_path):
    frame=history().iloc[:16]
    for kind in ('logistic','catboost'):
        model=toy_model(frame,kind)
        saved=save_inference(tmp_path/f'{kind}.joblib',model,RAW_COLUMNS,kind,dict(role='unit-only'),frame)
        assert saved['artifact_schema']==V3_SCHEMA
        np.testing.assert_array_equal(model.predict_proba(frame[RAW_COLUMNS]),saved['pipeline'].predict_proba(frame[RAW_COLUMNS]))
        assert saved['model'].input_schema==V3_SCHEMA


@settings(max_examples=30)
@given(st.sampled_from([1,3,5]),st.floats(-2000,2000,allow_nan=False,allow_infinity=False))
def test_v3_signed_elo_property(bo,elo):
    frame=history().iloc[:2].assign(elo_diff=elo,best_of=bo)
    prep=SymmetricFeaturesV3().fit(frame)
    np.testing.assert_allclose(prep.transform(swap_frame(frame,legacy_elo_sentinel=False)),-prep.transform(frame),atol=1e-12)

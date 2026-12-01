import io
from pathlib import Path

from hypothesis import given,settings,strategies as st
import joblib
import numpy as np
import pandas as pd
import pytest

from cs2_predictor.features import baseline
from cs2_predictor.modeling import predict_frame
from cs2_predictor.symmetric import RAW_COLUMNS,SymmetricFeatures,swap_frame

pytestmark=[pytest.mark.fast,pytest.mark.property]
FIX=Path(__file__).parent/'fixtures/continuous'


@st.composite
def frames(draw):
    finite=lambda low,high: st.floats(low,high,allow_nan=False,allow_infinity=False)
    row={'elo_diff':draw(finite(-300,300)),'best_of':draw(st.sampled_from([1,3,5,None])),'history_count':draw(st.sampled_from([0,1,4,5,10,19,20,50]))}
    for side in ('a','b'):
        for p,lo,hi in [('wr5',0,1),('wr10',0,1),('wr20',0,1),('count30',0,30),('rest',0,60),('h2h',0,1),('opp_strength',1200,1800)]:
            row[f'{p}_{side}']=draw(st.one_of(st.none(),finite(lo,hi)))
    return pd.DataFrame([row])


@given(frames())
def test_swap_involution_and_representation_antisymmetry(frame):
    pd.testing.assert_frame_equal(swap_frame(swap_frame(frame)),frame)
    prep=SymmetricFeatures().fit(frame)
    original=prep.transform(frame)
    assert np.isfinite(original).all().all()
    np.testing.assert_allclose(prep.transform(swap_frame(frame)),-original,atol=1e-12)
    np.testing.assert_allclose(baseline(frame)+baseline(swap_frame(frame)),1,atol=1e-12)


MODELS=[joblib.load(FIX/stage/f'{kind}.joblib')['model'] for stage in ('refit','corrected') for kind in ('logistic','catboost')]


@settings(max_examples=25)
@given(frames())
def test_saved_challengers_probability_and_fallback_properties(frame):
    for model in MODELS:
        p=predict_frame(model,frame,RAW_COLUMNS)
        q=predict_frame(model,swap_frame(frame),RAW_COLUMNS)
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        np.testing.assert_allclose(p+q,1,atol=1e-12,rtol=0)
        if frame.history_count.iloc[0]<5:
            np.testing.assert_array_equal(p,baseline(frame))


def test_corrected_train_inference_order_and_serialization():
    frame=pd.read_csv(FIX/'history.csv').iloc[:24]
    for model in MODELS[2:]:
        original=model.predict_proba(frame[RAW_COLUMNS])
        np.testing.assert_array_equal(original,model.predict_proba(frame[RAW_COLUMNS[::-1]]))
        stream=io.BytesIO()
        joblib.dump(model,stream)
        stream.seek(0)
        np.testing.assert_array_equal(original,joblib.load(stream).predict_proba(frame[RAW_COLUMNS]))
        medians=model.features_.medians_.copy()
        model.predict_proba(frame.assign(rest_a=1e8,rest_b=np.nan)[RAW_COLUMNS])
        assert model.features_.medians_==medians
        bad=frame.assign(rest_a=np.inf)
        with pytest.raises(ValueError,match='Infinite'):
            model.predict_proba(bad[RAW_COLUMNS])


def test_saved_scaler_statistics_are_train_only():
    history=pd.read_csv(FIX/'history.csv',float_precision='round_trip')
    boundary=pd.Timestamp('2026-09-12T19:36:16.664493+00:00')
    train=history[(pd.to_datetime(history.start,utc=True)<boundary)&(pd.to_datetime(history.end,utc=True)<boundary)]
    assert len(train)==521
    model=MODELS[2]
    values=model.features_.transform(train[RAW_COLUMNS]).to_numpy()
    expected_var=(values**2).mean(axis=0)
    expected_scale=np.sqrt(expected_var)
    expected_scale[expected_scale==0]=1
    assert model.scaler_.with_mean is False
    assert model.scaler_.n_samples_seen_==1042
    np.testing.assert_allclose(model.scaler_.var_,expected_var,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(model.scaler_.scale_,expected_scale,rtol=1e-12,atol=1e-12)
    assert model.estimator_.fit_intercept is False


@pytest.mark.parametrize('bo',[1,3,5])
def test_saved_corrected_models_no_common_bo_side_shift(bo):
    frame=pd.read_csv(FIX/'history.csv').iloc[:8].assign(best_of=bo,elo_diff=0)
    for c in RAW_COLUMNS:
        if c.endswith('_a'):
            frame[c[:-1]+'b']=frame[c]
    for model in MODELS[2:]:
        np.testing.assert_allclose(model.predict_proba(frame[RAW_COLUMNS])[:,1],.5,atol=1e-12)

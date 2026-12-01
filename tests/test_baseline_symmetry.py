"""Pre-retrain contract tests. No classifier is fitted in this file."""
import io
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from cs2_predictor.features import build_features, feature_columns
from cs2_predictor.modeling import predict_frame
from cs2_predictor.symmetric import (RAW_COLUMNS, SCHEMA, SymmetricBaselineClassifier,
                                     SymmetricFeatures, ml_probability, probability_one, swap_frame)
from cs2_predictor.tiers import eligible_matches, training_ready

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'tests/fixtures/continuous'


@pytest.fixture
def history():
    return pd.read_csv(FROZEN/'history.csv', float_precision='round_trip')


class FixedClassifier:
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        p = 1/(1+np.exp(-(.2 + np.asarray(X)[:, 0]*.01)))
        return np.column_stack([1-p, p])


@pytest.mark.parametrize('stage', ['evaluation', 'refit'])
@pytest.mark.parametrize('kind', ['logistic', 'catboost'])
def test_legacy_no_fit_swap_all_rows_and_formats(history, stage, kind, monkeypatch):
    saved = joblib.load(FROZEN/stage/f'{kind}.joblib')
    model, cols = saved['model'], saved['columns']
    monkeypatch.setattr(type(model), 'fit', lambda *a, **kw: pytest.fail('Inference attempted fitting'))
    for bo in (1, 3, 5, np.nan):
        probe = history.assign(best_of=bo)
        reverse = swap_frame(probe)
        for predictor in (lambda f: ml_probability(model, f, cols), lambda f: predict_frame(model, f, cols)):
            p, q = predictor(probe), predictor(reverse)
            np.testing.assert_allclose(p+q, 1, rtol=0, atol=1e-12)
    stream = io.BytesIO()
    joblib.dump(saved, stream)
    stream.seek(0)
    np.testing.assert_array_equal(predict_frame(model,history,cols), predict_frame(joblib.load(stream)['model'],history,cols))


def test_representation_swap_missing_schema_bo_h2h(history):
    prep = SymmetricFeatures().fit(history.iloc[:100])
    for bo in (1, 3, 5, np.nan):
        probe = history.assign(best_of=bo)
        np.testing.assert_allclose(prep.transform(swap_frame(probe)), -prep.transform(probe), atol=1e-12)
    assert len(prep.get_feature_names_out()) == 52
    assert not any('h2h' in c or c=='best_of' for c in prep.get_feature_names_out())
    probe = history.iloc[:2].copy()
    probe.loc[probe.index[0], 'rest_a'] = np.nan
    probe.loc[probe.index[1], 'rest_a'] = -999
    probe['rest_b'] = .5
    features = prep.transform(probe)
    assert list(features.rest_missing_diff) == [1,1]
    assert np.isfinite(features).all().all()
    h2h = probe.assign(h2h_a=.9,h2h_b=.1)
    pd.testing.assert_frame_equal(prep.transform(probe),prep.transform(h2h))
    pd.testing.assert_frame_equal(prep.transform(probe),prep.transform(probe[probe.columns[::-1]]))
    with pytest.raises(ValueError, match='Missing'):
        prep.transform(probe.drop(columns='wr5_a'))
    with pytest.raises(ValueError, match='Infinite'):
        prep.transform(probe.assign(rest_a=np.inf))
    pd.testing.assert_frame_equal(history,swap_frame(swap_frame(history)))


def test_new_schema_inference_neutrality_and_serialization_without_fit(history):
    model = SymmetricBaselineClassifier()
    model.features_ = SymmetricFeatures().fit(history.iloc[:100])
    model.scaler_, model.estimator_, model.classes_ = None, FixedClassifier(), np.array([0,1])
    for bo in (1,3,5,np.nan):
        probe=history.assign(best_of=bo)
        np.testing.assert_allclose(model.predict_proba(probe)[:,1]+model.predict_proba(swap_frame(probe))[:,1],1,atol=1e-12)
        equal=probe.copy()
        equal['elo_diff']=0
        for c in RAW_COLUMNS:
            if c.endswith('_a'):
                equal[c[:-1]+'b']=equal[c]
        np.testing.assert_array_equal(model.predict_proba(equal)[:,1],np.full(len(equal),.5))
    stream=io.BytesIO()
    joblib.dump(model,stream)
    stream.seek(0)
    np.testing.assert_array_equal(model.predict_proba(history),joblib.load(stream).predict_proba(history))


def test_preprocessing_statistics_train_only(history):
    train=history.iloc[:100]
    prep=SymmetricFeatures().fit(train)
    medians=prep.medians_.copy()
    prep.transform(history.iloc[100:].assign(rest_a=1e9,rest_b=np.nan))
    assert prep.medians_==medians
    pooled=train[['rest_a','rest_b']].to_numpy().ravel()
    assert prep.medians_['rest']==np.nanmedian(pooled)


def test_probability_class_index_and_validation(history):
    class ReverseClasses(FixedClassifier):
        classes_ = np.array([1,0])
        def predict_proba(self,X):
            return super().predict_proba(X)[:,::-1]
    values=np.zeros((3,1))
    np.testing.assert_array_equal(probability_one(FixedClassifier(),values),probability_one(ReverseClasses(),values))


def test_historical_feature_swap_and_time_boundaries():
    matches=[SimpleNamespace(**r) for r in json.loads((FROZEN/'temporal_matches.json').read_text())]
    frame=build_features(matches)
    reversed_matches=[]
    for m in matches:
        values={k:getattr(m,k) for k in ('id','start','end','winner','status','best_of')}
        reversed_matches.append(SimpleNamespace(**values,team_a=m.team_b,team_b=m.team_a))
    recomputed=build_features(reversed_matches)
    cols=feature_columns(frame)
    np.testing.assert_allclose(recomputed[cols],swap_frame(frame)[cols],atol=1e-9,equal_nan=True)
    assert (recomputed.y==1-frame.y).all()
    for boundary in ('2026-01-03T12:00:00+00:00','2026-01-05T12:00:00+00:00'):
        cut=pd.Timestamp(boundary)
        past=[m for m in matches if training_ready(m,cut)]
        old=build_features(past).set_index('id')
        np.testing.assert_allclose(frame.set_index('id').loc[old.index,cols],old[cols],atol=1e-12,equal_nan=True)

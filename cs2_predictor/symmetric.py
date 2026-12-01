"""Versioned, swap-equivariant baseline representation and inference.

Legacy objects keep their fitted preprocessing; v2 never sends a sentinel into
an estimator. No data loading, model registration or fitting at inference time.
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

PAIRS = ('wr5', 'wr10', 'wr20', 'count30', 'rest', 'opp_strength')
LEGACY_PAIRS = ('wr5', 'wr10', 'wr20', 'count30', 'rest', 'h2h', 'opp_strength')
RAW_COLUMNS = ['elo_diff', 'best_of'] + [f'{p}_{s}' for s in ('a', 'b') for p in LEGACY_PAIRS]
SCHEMA = 'baseline-symmetric-v2'
V3_SCHEMA = 'baseline-symmetric-v3'
NATIVE_SCHEMAS = (SCHEMA,V3_SCHEMA)


def validate_frame(frame):
    if not isinstance(frame, pd.DataFrame) or frame.columns.duplicated().any():
        raise ValueError('Expected a DataFrame with unique named columns')
    absent = set(RAW_COLUMNS) - set(frame.columns)
    if absent:
        raise ValueError(f'Missing baseline input columns: {sorted(absent)}')


def swap_frame(frame, *, legacy_elo_sentinel=True):
    """Swap sides; v2's reserved Elo sentinel becomes canonical NaN.

    For sentinel-coded input, swap twice equals its NaN-canonicalized form.
    Raw v1 numeric estimators and v3 native-NaN input use sentinel=False:
    their genuine signed values (including +/-999) must retain numeric meaning.
    """
    validate_frame(frame)
    swapped = frame.copy()
    elo=frame['elo_diff'].replace(-999.0,np.nan) if legacy_elo_sentinel else frame['elo_diff']
    swapped['elo_diff'] = -elo
    for p in LEGACY_PAIRS:
        swapped[f'{p}_a'] = frame[f'{p}_b']
        swapped[f'{p}_b'] = frame[f'{p}_a']
    if 'y' in frame:
        swapped['y'] = 1 - frame['y']
    return swapped


def probability_one(model, frame):
    classes = list(model.classes_)
    if set(classes) != {0, 1} or len(classes) != 2:
        raise ValueError('Baseline classifier must have binary classes 0 and 1')
    p = np.asarray(model.predict_proba(frame), dtype=float)
    if p.shape != (len(frame), 2) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid classifier probabilities')
    if not np.allclose(p.sum(axis=1), 1, atol=1e-12):
        raise ValueError('Class probabilities must sum to one')
    return p[:, classes.index(1)]


def ml_probability(model, frame, columns):
    """Symmetric raw ML probability, before history weighting and clipping."""
    raw = frame[columns]
    if getattr(model, 'input_schema', None) in NATIVE_SCHEMAS:
        return probability_one(model, raw)
    # Existing fitted models MUST retain their original sentinel/scaler path.
    reverse = swap_frame(raw,legacy_elo_sentinel=False)
    direct = probability_one(model, raw.fillna(-999.0))
    inverse = probability_one(model, reverse.fillna(-999.0))
    return (direct + (1 - inverse)) / 2


class SymmetricFeatures(TransformerMixin, BaseEstimator):
    """Odd features only: transform(swap(x)) == -transform(x).

    Pooling A/B medians makes missing imputation independent of source side.
    Indicators exist even if no training observation was missing. H2H is ignored.
    BO has no main effect and may only modify a directional difference.
    """
    def _numeric(self, frame):
        validate_frame(frame)
        if frame.elo_diff.eq(999).any():
            raise ValueError('Ambiguous +999 Elo in sentinel-coded v2; use native-NaN v3')
        used = ['elo_diff', 'best_of'] + [f'{p}_{s}' for p in PAIRS for s in ('a', 'b')]
        values = frame[used].astype(float).replace(-999.0, np.nan)
        if np.isinf(values.to_numpy()).any():
            raise ValueError('Infinite baseline feature')
        return values

    def fit(self, X, y=None):
        values = self._numeric(X)
        self.medians_ = {}
        for p in PAIRS:
            observed = values[[f'{p}_a', f'{p}_b']].to_numpy().ravel()
            observed = observed[~np.isnan(observed)]
            self.medians_[p] = float(np.median(observed)) if len(observed) else 0.0
        self.feature_names_in_ = np.asarray(RAW_COLUMNS, dtype=object)
        self.n_features_in_ = len(RAW_COLUMNS)
        odd = ['elo_diff'] + [c for p in PAIRS for c in (f'{p}_diff', f'{p}_missing_diff')]
        self.feature_names_out_ = np.asarray(odd + [f'{c}__{bo}' for bo in ('bo1', 'bo5', 'bo_unknown') for c in odd], dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, 'medians_')
        values = self._numeric(X)
        odd = {'elo_diff': values.elo_diff.fillna(0)}
        for p in PAIRS:
            a, b = values[f'{p}_a'], values[f'{p}_b']
            odd[f'{p}_diff'] = a.fillna(self.medians_[p]) - b.fillna(self.medians_[p])
            odd[f'{p}_missing_diff'] = a.isna().astype(float) - b.isna().astype(float)
        out = pd.DataFrame(odd, index=X.index)
        base = out.copy()
        for name, mask in (('bo1', values.best_of == 1), ('bo5', values.best_of == 5),
                           ('bo_unknown', ~values.best_of.isin([1, 3, 5]))):
            for c in base:
                out[f'{c}__{name}'] = base[c] * mask.astype(float)
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'feature_names_out_')
        return self.feature_names_out_.copy()


class SymmetricBaselineClassifier(ClassifierMixin, BaseEstimator):
    input_schema = SCHEMA
    feature_transformer_type = SymmetricFeatures

    def __init__(self, kind='logistic'):
        self.kind = kind

    def fit(self, X, y):
        validate_frame(X)
        if self.kind not in ('logistic', 'catboost'):
            raise ValueError('Unknown baseline classifier')
        target = np.asarray(y, dtype=int)
        if set(target) != {0, 1} or len(target) != len(X):
            raise ValueError('Training requires both binary outcome classes')
        self.features_ = self.feature_transformer_type().fit(X)
        features = self.features_.transform(X)
        augmented = pd.concat([features, -features], ignore_index=True)
        augmented_y = np.concatenate([target, 1-target])
        weights = np.full(len(augmented), .5)
        self.scaler_ = None
        if self.kind == 'logistic':
            self.scaler_ = StandardScaler(with_mean=False).fit(augmented)
            inputs = self.scaler_.transform(augmented)
            self.estimator_ = LogisticRegression(C=.1, fit_intercept=False, max_iter=1000, random_state=42)
        else:
            inputs = augmented
            self.estimator_ = CatBoostClassifier(iterations=200, depth=4, learning_rate=.04, loss_function='Logloss',
                                                random_seed=42, thread_count=2, verbose=False, allow_writing_files=False)
        self.estimator_.fit(inputs, augmented_y, sample_weight=weights)
        self.classes_ = np.asarray([0, 1])
        self.feature_names_in_ = np.asarray(RAW_COLUMNS, dtype=object)
        self.n_features_in_ = len(RAW_COLUMNS)
        self.train_rows_ = len(X)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, 'estimator_')
        features = self.features_.transform(X)
        reverse = -features
        if self.scaler_ is not None:
            features = self.scaler_.transform(features)
            reverse = self.scaler_.transform(reverse)
        p = (probability_one(self.estimator_, features) + (1-probability_one(self.estimator_, reverse))) / 2
        return np.column_stack([1-p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= .5).astype(int)


def candidates_v2(frame):
    models = {}
    if len(frame) >= 60 and frame.y.nunique() == 2:
        models['logistic'] = SymmetricBaselineClassifier('logistic')
    if len(frame) >= 200 and frame.y.value_counts().min() >= 30:
        models['catboost'] = SymmetricBaselineClassifier('catboost')
    return models

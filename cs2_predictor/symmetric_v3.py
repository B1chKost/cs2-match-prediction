"""Native-NaN baseline v3, intentionally incompatible with v1/v2 artifacts.

Signed Elo has no magic missing value: -999 and +999 are genuine numbers here.
Sentinel-coded datasets must explicitly call from_legacy_sentinels first.
The existing v2 artifact class and its fitted preprocessing remain separate.
"""
import numpy as np
from .symmetric import (PAIRS,RAW_COLUMNS,V3_SCHEMA,SymmetricFeatures,
                        SymmetricBaselineClassifier,validate_frame)


def from_legacy_sentinels(frame):
    """Explicit lossy v1/v2 adapter: reserved -999 becomes NaN, before swap.

    Never apply to native signed Elo data where -999 can be a genuine rating
    difference. The caller must declare the source schema, not guess it.
    """
    validate_frame(frame)
    result=frame.copy()
    result[RAW_COLUMNS]=result[RAW_COLUMNS].astype(float).replace(-999.,np.nan)
    return result


class SymmetricFeaturesV3(SymmetricFeatures):
    """52 odd columns; pooled train medians and fixed signed missing flags.

    LR has no intercept, no centering and no standalone BO term. All BO terms
    multiply an odd directional feature. Both-missing pairs are neutral;
    one-sided missingness retains a signed indicator even if unseen in train.
    """
    def _numeric(self,frame):
        validate_frame(frame)
        used=['elo_diff','best_of']+[f'{p}_{s}' for p in PAIRS for s in ('a','b')]
        values=frame[used].astype(float)
        if np.isinf(values.to_numpy()).any():
            raise ValueError('Infinite baseline feature')
        sides=[f'{p}_{s}' for p in PAIRS for s in ('a','b')]
        if values[sides].eq(-999).any().any() or values.best_of.eq(-999).any():
            raise ValueError('Explicitly adapt legacy sentinel input before native-NaN v3')
        if not (values.best_of.isna()|values.best_of.isin([1,3,5])).all():
            raise ValueError('best_of must be 1, 3, 5 or NaN')
        return values


class SymmetricBaselineClassifierV3(SymmetricBaselineClassifier):
    input_schema=V3_SCHEMA
    feature_transformer_type=SymmetricFeaturesV3

    def fit(self,X,y):
        target=np.asarray(y)
        if target.ndim!=1 or len(target)!=len(X) or not np.isin(target,[0,1]).all():
            raise ValueError('V3 targets must be binary before integer encoding')
        return super().fit(X,target)


def candidates_v3(frame):
    models={}
    if len(frame)>=60 and frame.y.nunique()==2:
        models['logistic']=SymmetricBaselineClassifierV3('logistic')
    if len(frame)>=200 and frame.y.value_counts().min()>=30:
        models['catboost']=SymmetricBaselineClassifierV3('catboost')
    return models

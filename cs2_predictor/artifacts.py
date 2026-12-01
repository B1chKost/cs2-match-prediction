"""Serializable inference preprocessing and reproducibility metadata."""
import hashlib
import platform
from importlib.metadata import version

import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from .symmetric import NATIVE_SCHEMAS


def fill_missing(frame):
    return frame.fillna(-999.0)


def save_inference(path, model, columns, name, metadata, frame):
    schema = getattr(model, 'input_schema', None)
    corrected = schema in NATIVE_SCHEMAS
    pipeline = (make_pipeline(model) if corrected else make_pipeline(FunctionTransformer(fill_missing, validate=False), model)) if model is not None else None
    artifact = {"model": model, "pipeline": pipeline, "columns": list(columns), "selected": name,
                "artifact_schema": schema if corrected else "inference-v1", "metadata": metadata,
                "libraries": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "catboost", "joblib")},
                "python": platform.python_version(),
                "preprocessing": {"missing": "pooled train median + signed missing indicators; H2H excluded" if corrected else "fillna(-999.0)",
                                  "inference_policy": "swap-average-v1" if model is not None else "elo-unchanged",
                                  "feature_order": list(columns)},
                "parameters": model.get_params(deep=True) if model is not None else {"initial_elo":1500, "k":24, "series_format_used":False}}
    joblib.dump(artifact, path)
    loaded = joblib.load(path)
    if model is not None:
        import numpy as np
        before = pipeline.predict_proba(frame[columns])
        after = loaded["pipeline"].predict_proba(frame[columns])
        np.testing.assert_array_equal(before, after)
    return loaded


def frame_hash(frame):
    return hashlib.sha256(frame.to_csv(index=False, float_format="%.17g").encode()).hexdigest()

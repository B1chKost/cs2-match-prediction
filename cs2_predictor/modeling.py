import json
import os
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, auc, average_precision_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sqlalchemy import select

from .db import Match, ModelRun, utcnow
from .features import baseline, build_features, feature_columns
from .tiers import TIER_POLICY, eligible_matches, training_ready
from .symmetric import SCHEMA, V3_SCHEMA, candidates_v2, ml_probability


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        raise ValueError("Metrics require nonempty matching 1-D outcomes and probabilities")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Outcomes must be binary and probabilities finite in 0..1")
    y = y.astype(int)
    predicted_class = (p >= .5).astype(int)
    observed, predicted = calibration_curve(y, p, n_bins=10, strategy="uniform")
    both_classes = len(np.unique(y)) == 2
    per_class = {}
    for name, target, score, label in [("A", y, p, 1), ("B", 1-y, 1-p, 0)]:
        # With one outcome class the discrimination curve is uninformative.
        curve_precision, curve_recall, thresholds = precision_recall_curve(target, score) if both_classes else ([], [], [])
        per_class[name] = {
            "support": int(target.sum()), "positive_rate": float(target.mean()),
            "precision": float(precision_score(y, predicted_class, pos_label=label, zero_division=0)),
            "recall": float(recall_score(y, predicted_class, pos_label=label, zero_division=0)),
            "f1": float(f1_score(y, predicted_class, pos_label=label, zero_division=0)),
            "average_precision": float(average_precision_score(target, score)) if both_classes else None,
            "pr_auc": float(auc(curve_recall, curve_precision)) if both_classes else None,
            "pr_curve": {"precision": list(map(float, curve_precision)), "recall": list(map(float, curve_recall)), "thresholds": list(map(float, thresholds))}}
    clipped = np.clip(p, .001, .999)
    return {"n": len(y), "threshold": .5, "positive_class": "A", "positive_rate": float(y.mean()),
            "accuracy": float(accuracy_score(y, predicted_class)),
            "precision": per_class["A"]["precision"], "recall": per_class["A"]["recall"], "f1": per_class["A"]["f1"],
            "f1_macro": float(f1_score(y, predicted_class, labels=[0, 1], average="macro", zero_division=0)),
            "average_precision": per_class["A"]["average_precision"], "pr_auc": per_class["A"]["pr_auc"],
            "average_precision_macro": float(np.mean([v["average_precision"] for v in per_class.values()])) if both_classes else None,
            "roc_auc": float(roc_auc_score(y, p)) if both_classes else None,
            "log_loss": float(log_loss(y, np.column_stack([1-clipped, clipped]), labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)), "per_class": per_class,
            "confusion_matrix": confusion_matrix(y, predicted_class, labels=[0, 1]).tolist(),
            "warnings": [] if both_classes else ["Single outcome class: AP, PR-AUC and ROC-AUC are unavailable"],
            "calibration": {"predicted": predicted.tolist(), "observed": observed.tolist()}}


def evaluate_run(run):
    """Add current metrics using frozen pre-match test predictions; never refit."""
    snapshot = Path(run.artifact).parent / "historical_test.csv"
    if not snapshot.exists():
        raise ValueError("Historical prediction snapshot missing; cannot recompute test metrics")
    frame = pd.read_csv(snapshot)
    report = {**run.report, "test": {}}
    if len(frame):
        report["test"] = {column[2:]: metrics(frame.y.to_numpy(), frame[column].to_numpy())
                          for column in frame.columns if column.startswith("p_")}
    report["test_metrics_source"] = "frozen historical_test.csv (no refit)"
    return report


def candidates(frame):
    return candidates_v2(frame)


def x(frame, columns):
    # Fixed sentinel rather than a statistic estimated on future observations.
    return frame[columns].fillna(-999.0)


def dates(values):
    return pd.to_datetime(values, utc=True, format="ISO8601")


def predict_frame(model, frame, columns):
    # ML missing-Elo contracts must also hold in the fallback branch. V2 uses
    # reserved -999; v3 has native NaN and genuine signed numeric Elo values.
    # The production Elo/v1 numeric contract and rating updates are unchanged.
    schema=getattr(model,'input_schema',None)
    elo_frame=frame
    if schema in (SCHEMA,V3_SCHEMA):
        elo_values=frame.elo_diff.replace(-999.,np.nan) if schema==SCHEMA else frame.elo_diff
        elo_frame=frame.assign(elo_diff=elo_values.fillna(0))
    elo = baseline(elo_frame)
    if model is None:
        return elo
    p = ml_probability(model, frame, columns)
    weight = np.minimum(frame.history_count.to_numpy() / 20, 1)
    # Fallback for fewer than five prior results; smooth transition thereafter.
    weight = np.where(frame.history_count.to_numpy() < 5, 0, weight)
    return np.clip(elo * (1-weight) + p * weight, .01, .99)


def train(session, months=6, demo=False, cutoff=None, reference_run=None):
    if months < 6:
        raise ValueError("At least six calendar months required for 4/1/1 split")
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else pd.Timestamp.now(tz="UTC")
    if cutoff.tzinfo is None or cutoff > pd.Timestamp.now(tz="UTC"):
        raise ValueError("Training cutoff must include timezone and cannot be in future")
    matches = eligible_matches(session, demo)
    completed = [m for m in matches if training_ready(m, cutoff)]
    frame = build_features(completed)
    if frame.empty:
        raise ValueError("No completed usable S/A/B tournament matches. Sync tournament tiers or import CSV with tournament metadata.")
    start = cutoff - pd.DateOffset(months=months)
    val_start, test_start = cutoff - pd.DateOffset(months=2), cutoff - pd.DateOffset(months=1)
    # Feature warm-up may use earlier results, but training labels stay in window.
    frame = frame[(dates(frame.start) >= start) & (dates(frame.end) < cutoff)].copy()
    if frame.empty:
        raise ValueError("No results in requested history window")
    columns = feature_columns(frame)
    train_set = frame[(dates(frame.start) < val_start) & (dates(frame.end) < val_start)]
    val = frame[(dates(frame.start) >= val_start) & (dates(frame.end) < test_start)]
    test = frame[dates(frame.start) >= test_start]
    report = {"demo": demo, "tier_policy": TIER_POLICY, "allowed_tiers": ["S", "A", "B"],
              "window_start": start.isoformat(), "validation_start": val_start.isoformat(),
              "test_start": test_start.isoformat(), "cutoff": cutoff.isoformat(),
              "sizes": {"train": len(train_set), "validation": len(val), "test": len(test)},
              "validation": {}, "test": {}, "walk_forward": [], "warnings": []}
    fitted = {}
    for name, model in candidates(train_set).items():
        model.fit(train_set[columns], train_set.y.astype(int))
        fitted[name] = model
    for name, model in {"elo": None, **fitted}.items():
        if len(val):
            report["validation"][name] = metrics(val.y, predict_frame(model, val, columns))
        if len(test):
            report["test"][name] = metrics(test.y, predict_frame(model, test, columns))
    selected = "elo"
    if len(val) >= 20 and len(test) >= 20:
        selected = min(report["validation"], key=lambda n: report["validation"][n]["log_loss"])
    else:
        report["warnings"].append("Insufficient temporal holdouts (need >=20 each): Elo fallback; metrics are provisional")
    if "catboost" not in fitted:
        report["warnings"].append("CatBoost not evaluated: need >=200 training rows and >=30 per class")
    # Expanding monthly folds. Each fit uses only results ended before fold start.
    for offset in (2, 1):
        boundary = cutoff - pd.DateOffset(months=offset)
        end = cutoff - pd.DateOffset(months=offset-1) if offset > 1 else cutoff
        past = frame[(dates(frame.start) < boundary) & (dates(frame.end) < boundary)]
        future = frame[(dates(frame.start) >= boundary) & (dates(frame.start) < end)]
        fold_models = candidates(past)
        fold_report = {"start": boundary.isoformat(), "end": end.isoformat(), "train": len(past), "metrics": {}}
        if len(future):
            fold_report["metrics"]["elo"] = metrics(future.y, baseline(future))
            for name, model in fold_models.items():
                model.fit(past[columns], past.y.astype(int))
                fold_report["metrics"][name] = metrics(future.y, predict_frame(model, future, columns))
        report["walk_forward"].append(fold_report)
    version = uuid.uuid4().hex
    current_production = latest_run(session, demo)
    challenger_only = current_production is not None
    directory = Path(os.getenv("CS2_ARTIFACTS", "artifacts")) / "challengers" / version
    directory.mkdir(parents=True, exist_ok=False)
    # Immutable historical predictions remain separate from the production refit.
    historical = test[["id", "start", "y"]].copy()
    for name, model in {"elo": None, **fitted}.items():
        historical[f"p_{name}"] = predict_frame(model, test, columns) if len(test) else []
    historical.to_csv(directory / "historical_test.csv", index=False)
    from .artifacts import frame_hash, save_inference
    report.update(feature_schema=SCHEMA, inference_policy="swap-average-v1", bundle_version=version, role="challenger" if challenger_only else "production",
                  data_sha256=frame_hash(frame), reference_run=reference_run)
    frame.to_csv(directory / "model_ready.csv", index=False, float_format="%.17g")
    if reference_run:
        reference = session.get(ModelRun, reference_run)
        if reference is None or reference.demo != demo:
            raise ValueError("Unknown or mismatched reference run")
        old = pd.read_csv(Path(reference.artifact).parent / "historical_test.csv")
        old_ids, new_ids = set(old.id), set(test.id)
        report["reproduction"] = {"reference_cutoff": reference.report.get("cutoff"), "same_test_ids": old_ids == new_ids,
                                  "added_test_ids": sorted(new_ids-old_ids), "removed_test_ids": sorted(old_ids-new_ids),
                                  "old_sizes": reference.report.get("sizes"),
                                  "limitation": "Original training dataset was not snapshotted; current normalized rows/tier may contain later corrections. Exact reproduction cannot be certified."}
    full_models = candidates(frame)
    for model in full_models.values():
        model.fit(frame[columns], frame.y.astype(int))
    for stage, models, sample in [("evaluation", fitted, train_set), ("refit", full_models, frame)]:
        folder = directory / stage
        folder.mkdir()
        for name, model in {"elo": None, **models}.items():
            save_inference(folder / f"{name}.joblib", model, columns, name,
                           {"cutoff": cutoff.isoformat(), "stage": stage, "role": "challenger", "tier_policy": TIER_POLICY,
                            "bundle_version": version, "train_rows": len(sample), "data_sha256": frame_hash(sample),
                            "split": report["sizes"], "months": months}, sample)
    final = full_models.get(selected)
    report["selected"] = selected
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    artifact = directory / "production.joblib"
    # A legacy first run may bootstrap production. Existing production is never
    # replaced: challenger rows are excluded by latest_run().
    save_inference(artifact, final, columns, selected, {"cutoff": cutoff.isoformat(), "role": report["role"]}, frame)
    run = ModelRun(id=version, demo=demo, model_name=selected, trained_until=cutoff.isoformat(), artifact=str(artifact.resolve()), report=report)
    session.add(run)
    for name in ("elo", *full_models):
        session.add(ModelRun(id=f"{version}-{name}", demo=demo, model_name=name, trained_until=cutoff.isoformat(),
                             artifact=str((directory / "refit" / f"{name}.joblib").resolve()),
                             report={"role":"challenger", "tier_policy":TIER_POLICY, "bundle_version":version}))
    session.commit()
    return run


def latest_run(session, demo=False):
    return next((run for run in session.scalars(select(ModelRun).where(ModelRun.demo == demo).order_by(ModelRun.created_at.desc()))
                 if run.report.get("role", "production") != "challenger"), None)


def forecast(session, match, run=None, as_of=None):
    now = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        raise ValueError("Forecast timestamp requires timezone")
    if match.status != "not_started" or pd.Timestamp(match.start) <= now:
        raise ValueError("Predictions allowed only before scheduled start")
    # Exclude even anomalous future-dated results. Model cannot postdate forecast.
    history = [m for m in eligible_matches(session, match.demo) if training_ready(m, now)]
    frame = build_features(history, [match])
    run = run or latest_run(session, match.demo)
    legacy_model = run is not None and run.report.get("tier_policy") != TIER_POLICY
    if legacy_model:
        run = None
    model, columns, name, version = None, feature_columns(frame), "elo", "elo-v2-tier-sab"
    if run:
        if run.demo != match.demo or pd.Timestamp(run.trained_until) > now or pd.Timestamp(run.created_at) > now:
            raise ValueError("Invalid model cutoff or demo scope")
        artifact = joblib.load(run.artifact)
        model, columns = artifact["model"], artifact["columns"]
        name, version = run.model_name, run.id
    count = int(frame.history_count.iloc[0])
    warning = "Недостаточная история: Elo fallback и сглаживание" if count < 5 else ("Вероятности сглажены из-за короткой истории" if count < 20 else "")
    if count < 5:
        name = "elo-fallback"
    if legacy_model:
        warning += " Модель обучена до фильтра tier: используется Elo, запустите обучение заново."
    return float(predict_frame(model, frame, columns)[0]), name, version, warning, run

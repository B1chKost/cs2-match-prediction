"""Read-only inference diagnostics; never fit or change production selection."""
from pathlib import Path

import joblib
import pandas as pd
from sqlalchemy import select

from .db import ModelRun
from .features import baseline, build_features, feature_columns
from .modeling import predict_frame, x
from .symmetric import ml_probability
from .tiers import TIER_POLICY, eligible_matches, training_ready


def compare_models(session, match, as_of):
    at = pd.Timestamp(as_of)
    if at.tzinfo is None or pd.Timestamp(match.start) <= at or match.status != "not_started":
        raise ValueError("Comparison requires an aware pre-match timestamp and not_started match")
    history = [m for m in eligible_matches(session, match.demo) if training_ready(m, at)]
    frame = build_features(history, [match])
    count = int(frame.history_count.iloc[0])
    elo = float(baseline(frame)[0])
    runs = {}
    for run in session.scalars(select(ModelRun).where(ModelRun.demo == match.demo).order_by(ModelRun.created_at.desc())):
        runs.setdefault(run.model_name, run)
    result = [{"model": "elo", "version": "elo-v2-tier-sab", "status": "Встроенный baseline", "raw_probability": None,
               "probability_a": elo, "fallback": "Сглаживание к 50%" if count < 10 else "Нет",
               "reason": "Elo не использует BO1/BO3/BO5; формат не меняет вероятность серии"}]
    elo_run = runs.get("elo")
    if elo_run and pd.Timestamp(elo_run.created_at) <= at and pd.Timestamp(elo_run.trained_until) <= at:
        try:
            saved = joblib.load(elo_run.artifact)
            if saved.get("selected") == "elo" and saved.get("model") is None:
                result[0].update(version=elo_run.id, status="Загружена (встроенный Elo)")
        except Exception:
            result[0]["reason"] += "; файл snapshot недоступен, используется встроенная версия"
    for name in ("logistic", "catboost"):
        run = runs.get(name)
        row = {"model": name, "version": run.id if run else "—", "status": "Недоступна", "raw_probability": None,
               "probability_a": None, "fallback": "Не применялся: прогноз отсутствует", "reason": "Обученный артефакт не сохранён; test CSV не содержит модель для inference"}
        try:
            if run is not None:
                if run.report.get("tier_policy") != TIER_POLICY:
                    raise ValueError("Несовместимая политика tier")
                if pd.Timestamp(run.trained_until) > at or pd.Timestamp(run.created_at) > at:
                    raise ValueError("Модель обучена/создана позже момента прогноза")
                if not Path(run.artifact).is_file():
                    raise ValueError("Файл артефакта отсутствует")
                artifact = joblib.load(run.artifact)
                model, columns = artifact["model"], artifact["columns"]
                if model is None or artifact.get("selected") != name:
                    raise ValueError("Артефакт не содержит заявленный классификатор")
                if not columns or not set(columns).issubset(feature_columns(frame)):
                    raise ValueError("Несовместимые колонки признаков")
                inference = artifact.get("pipeline")
                original = inference.predict_proba(frame[columns])[0, 1] if inference is not None else model.predict_proba(x(frame, columns))[0, 1]
                raw = ml_probability(model, frame, columns)[0]
                row.update(status="Загружена", raw_probability=float(raw),
                           original_probability=float(original), inference_policy="swap-average-v1",
                           probability_a=float(predict_frame(model, frame, columns)[0]),
                           fallback="Elo fallback: история <5" if count < 5 else f"Смешивание с Elo; вес ML {count/20:.0%}" if count < 20 else "Нет",
                           reason="Симметричный inference A/B; BO не создаёт общий сдвиг в пользу стороны. Старый preprocessing сохранён только для старых весов.")
        except Exception as exc:
            row["reason"] = f"Ошибка загрузки/inference: {exc}"
        result.append(row)
    return {"as_of": at.isoformat(), "history_count": count, "rows": result}

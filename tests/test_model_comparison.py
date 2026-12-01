from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sqlalchemy import select

from cs2_predictor.db import ModelRun, database
from cs2_predictor.features import build_features, feature_columns
from cs2_predictor.ingest import import_rows
from cs2_predictor.comparison import compare_models
from cs2_predictor.db import Match
from cs2_predictor.tiers import TIER_POLICY


@pytest.fixture
def context(tmp_path):
    now = pd.Timestamp.now(tz="UTC")
    with database(tmp_path / "compare.db")() as session:
        import_rows(session, [dict(id="1", team_a_id="a", team_b_id="b", start=(now+pd.Timedelta(days=1)).isoformat(),
                                  status="not_started", best_of=5)])
        yield session, session.scalar(select(Match)), now, tmp_path


def test_missing_models_are_not_replaced_by_elo(context):
    session, match, now, _ = context
    result = compare_models(session, match, now)
    assert result["as_of"] == now.isoformat()
    assert result["rows"][0]["probability_a"] == .5
    assert all(r["probability_a"] is None for r in result["rows"][1:])
    assert "BO1/BO3/BO5" in result["rows"][0]["reason"]
    match.best_of = 1
    assert compare_models(session, match, now)["rows"][0]["probability_a"] == .5


def test_loaded_ml_shows_real_output_and_explicit_cold_fallback(context):
    session, match, now, folder = context
    frame = build_features([], [match])
    columns = feature_columns(frame)
    x = pd.concat([frame[columns].fillna(-999)] * 4, ignore_index=True)
    classifier = LogisticRegression().fit(x, [0, 1, 1, 1])
    path = folder / "lr.joblib"
    joblib.dump(dict(model=classifier, columns=columns, selected="logistic"), path)
    session.add(ModelRun(id="unit-lr", demo=False, model_name="logistic", trained_until=(now-pd.Timedelta(days=1)).isoformat(),
                         created_at=(now-pd.Timedelta(hours=1)).isoformat(), artifact=str(path), report={"tier_policy": TIER_POLICY}))
    session.commit()
    row = compare_models(session, match, now)["rows"][1]
    assert row["status"] == "Загружена"
    assert row["original_probability"] > .6
    assert row["raw_probability"] == pytest.approx(.5)
    assert row["probability_a"] == .5
    assert "fallback" in row["fallback"]
    session.get(ModelRun, "unit-lr").created_at = (now+pd.Timedelta(days=1)).isoformat()
    session.commit()
    unavailable = compare_models(session, match, now)["rows"][1]
    assert unavailable["probability_a"] is None and "позже" in unavailable["reason"]

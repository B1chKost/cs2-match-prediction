import hashlib

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import select

from cs2_predictor.db import ModelRun, database
from cs2_predictor.demo import generate
from cs2_predictor.ingest import import_csv
from cs2_predictor.modeling import latest_run, train, predict_frame, x


def test_all_pipelines_reload_exactly_and_leave_production_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("CS2_ARTIFACTS", str(tmp_path / "artifacts"))
    monkeypatch.setenv("CS2_DB", str(tmp_path / "models.db"))
    with database(tmp_path / "models.db")() as session:
        import_csv(session, generate(tmp_path / "demo.csv", count=600), demo=True)
        production = train(session, demo=True)
        digest = hashlib.sha256(open(production.artifact, "rb").read()).hexdigest()
        second = train(session, demo=True, cutoff=production.report["cutoff"], reference_run=production.id)
        assert latest_run(session, True).id == production.id
        assert second.report["role"] == "challenger"
        assert hashlib.sha256(open(production.artifact, "rb").read()).hexdigest() == digest
        assert second.report["reproduction"]["same_test_ids"]
        from pathlib import Path
        folder = Path(second.artifact).parent
        frame = pd.read_csv(folder / "model_ready.csv")
        for name in ("elo", "logistic", "catboost"):
            path = folder / "refit" / f"{name}.joblib"
            loaded = joblib.load(path)
            assert loaded["selected"] == name
            assert loaded["metadata"]["stage"] == "refit"
            assert "scikit-learn" in loaded["libraries"]
            assert loaded["columns"] == loaded["preprocessing"]["feature_order"]
            before = predict_frame(loaded["model"], frame, loaded["columns"])
            again = joblib.load(path)
            np.testing.assert_array_equal(before, predict_frame(again["model"], frame, again["columns"]))
            if name != "elo":
                np.testing.assert_array_equal(loaded["pipeline"].predict_proba(frame[loaded["columns"]]),
                                              loaded["model"].predict_proba(x(frame, loaded["columns"])))
        assert session.get(ModelRun, f"{second.id}-catboost").report["role"] == "challenger"
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app/streamlit_app.py", default_timeout=30).run()
    app.sidebar.toggle[0].set_value(True).run()
    app.sidebar.radio[0].set_value("Predictions").run()
    assert not app.error and not app.exception
    comparison = next(item.value for item in app.dataframe if "Диагностика" in item.value.columns)
    assert all(value.startswith("Загружена") for value in comparison["Статус"])
    probability_columns = [column for column in comparison if column.startswith("P(")]
    assert len(probability_columns) == 2
    assert not comparison[probability_columns].eq("Недоступно").any().any()
    assert any(item.value == "Сравнение моделей" for item in app.subheader)
    assert not any(block.label == "Сравнение моделей" for block in app.expander)

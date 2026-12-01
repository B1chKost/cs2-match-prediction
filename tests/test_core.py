from types import SimpleNamespace
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select

from cs2_predictor.db import Match, Prediction, RawMatch, Team, database
from cs2_predictor.demo import generate
from cs2_predictor.features import FeatureState, baseline, build_features, elo_probability
from cs2_predictor.ingest import PandaScore, import_csv, import_rows, settle
from cs2_predictor.modeling import forecast, train
from cs2_predictor.service import market, save_prediction


@pytest.fixture
def session(tmp_path):
    with database(tmp_path / "test.db")() as s:
        yield s


def match(i, start, end, winner=1, a=1, b=2):
    return SimpleNamespace(id=i, start=f"2026-01-{start:02d}T12:00:00+00:00",
                           end=f"2026-01-{end:02d}T13:00:00+00:00", team_a=a, team_b=b,
                           winner=winner, status="finished", best_of=3)


def test_elo():
    assert elo_probability(1500, 1500) == .5
    assert elo_probability(1700, 1500) > .5
    state = FeatureState()
    state.update(match(1, 1, 1))
    assert state.ratings[1] == 1512
    assert state.ratings[2] == 1488
    assert sum(state.ratings.values()) == 3000


def test_ev_and_no_vig():
    calc = market(.6, 2, 1.8)
    assert calc["a"]["ev"] == pytest.approx(.2)
    assert calc["a"]["no_vig"] + calc["b"]["no_vig"] == pytest.approx(1)
    assert calc["overround"] == pytest.approx(1/2+1/1.8-1)
    for invalid in (1, 0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            market(.6, invalid, 2)


def test_no_future_leakage_and_overlapping_matches():
    first, overlap, future = match(1, 1, 3), match(2, 2, 2, 2), match(3, 4, 4)
    frame = build_features([first, overlap, future]).set_index("id")
    assert frame.loc[1, "elo_diff"] == 0
    assert frame.loc[2, "elo_diff"] == 0  # first result not yet available
    changed = match(3, 4, 4, 2)
    later = build_features([first, overlap, changed]).set_index("id")
    pd.testing.assert_frame_equal(frame.drop(columns="y"), later.drop(columns="y"))
    assert frame.loc[3, "history_count"] == 2
    # Opponent strength is captured at corresponding start, before overlapping results.
    assert frame.loc[3, "opp_strength_a"] == 1500


def test_new_team_fallback():
    frame = build_features([match(1, 1, 1)])
    assert baseline(frame)[0] == .5


def test_idempotent_import_and_names_are_not_ids(session, tmp_path):
    path = generate(tmp_path / "demo.csv", count=12)
    first = import_csv(session, path, demo=True)
    second = import_csv(session, path, demo=True)
    assert first["loaded"] == 18
    assert second["unchanged"] == 18
    assert session.scalar(select(func.count()).select_from(Match)) == 18
    assert session.scalar(select(func.count()).select_from(RawMatch)) == 18
    assert session.scalar(select(func.count()).select_from(Team)) == 8


def test_invalid_and_incomplete_are_reported(session):
    row = dict(id="1", team_a_id="a", team_b_id="b", team_a_name="same", team_b_name="same",
               start="2026-01-01T12:00:00Z", end="", status="finished", winner_id="", best_of="")
    report = import_rows(session, [row, {**row, "id": "2", "team_a_id": ""}], demo=True)
    assert report["loaded"] == report["incomplete"] == report["discarded"] == 1
    assert session.scalar(select(func.count()).select_from(Team)) == 2


def test_end_to_end_models_forecast_settlement(session, tmp_path, monkeypatch):
    monkeypatch.setenv("CS2_ARTIFACTS", str(tmp_path / "artifacts"))
    import_csv(session, generate(tmp_path / "demo.csv", count=600), demo=True)
    run = train(session, demo=True)
    assert set(run.report["test"]) == {"elo", "logistic", "catboost"}
    assert len(run.report["walk_forward"]) == 2
    assert run.report["sizes"]["test"] > 20
    before = json.dumps(run.report, sort_keys=True)
    upcoming = session.scalar(select(Match).where(Match.status == "not_started"))
    p, *_ = forecast(session, upcoming)
    assert 0 < p < 1
    prediction = save_prediction(session, upcoming, "test", 2, 2)
    assert prediction.created_at and prediction.model_version
    upcoming.status = "finished"
    upcoming.winner = upcoming.team_a
    session.commit()
    settle(session)
    assert session.get(Prediction, prediction.id).outcome == 1
    assert json.dumps(run.report, sort_keys=True) == before
    with pytest.raises(ValueError):
        forecast(session, upcoming)


def test_sparse_data_is_honest_baseline(session, tmp_path, monkeypatch):
    monkeypatch.setenv("CS2_ARTIFACTS", str(tmp_path / "artifacts"))
    import_csv(session, generate(tmp_path / "demo.csv", count=12), demo=True)
    run = train(session, demo=True)
    assert run.model_name == "elo"
    assert run.report["warnings"]
    assert set(run.report["test"]) == {"elo"}


def test_api_retry_pagination_and_no_token_in_url():
    calls, sleeps = [], []
    class Response:
        def __init__(self, status, payload, headers=None):
            self.status_code, self.payload, self.headers = status, payload, headers or {}
        def json(self):
            return self.payload
    responses = iter([Response(429, [], {"Retry-After": "1"}), Response(200, [{"id": i} for i in range(100)]), Response(200, [])])
    class Http:
        def get(self, url, **kwargs):
            calls.append((url, kwargs))
            return next(responses)
    pages = list(PandaScore("secret", Http(), sleeps.append).pages("past", {}))
    assert len(pages) == 2
    assert sleeps == [1, .5]
    assert calls[-1][1]["params"]["page"] == 2
    assert all("secret" not in url for url, _ in calls)


def test_demo_isolation(session, tmp_path):
    import_csv(session, generate(tmp_path / "demo.csv", count=12), demo=True)
    assert not list(session.scalars(select(Match).where(Match.demo == False)))
    report = import_csv(session, tmp_path / "demo.csv", demo=False)
    assert report["loaded"] == 0
    assert report["discarded"] == 18
    assert not list(session.scalars(select(Match).where(Match.demo == False)))


def test_equal_timestamp_result_not_visible():
    first = match(1, 1, 2)
    second = match(2, 2, 2)
    second.start = first.end
    frame = build_features([first, second]).set_index("id")
    assert frame.loc[2, "history_count"] == 0


def test_future_labels_excluded_from_training(session, tmp_path, monkeypatch):
    monkeypatch.setenv("CS2_ARTIFACTS", str(tmp_path / "artifacts"))
    import_csv(session, generate(tmp_path / "demo.csv", count=12), demo=True)
    # An anomalous finished fixture with end in future must not enter training.
    upcoming = session.scalar(select(Match).where(Match.status == "not_started"))
    upcoming.status, upcoming.winner, upcoming.end = "finished", upcoming.team_a, upcoming.start
    session.commit()
    run = train(session, demo=True)
    assert sum(run.report["sizes"].values()) <= 12


def test_api_auth_error_does_not_leak_token():
    class Http:
        def get(self, *args, **kwargs):
            return SimpleNamespace(status_code=403)
    with pytest.raises(RuntimeError, match="HTTP 403") as error:
        list(PandaScore("private-token", Http()).pages("past", {}))
    assert "private-token" not in str(error.value)


def test_streamlit_pages(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("CS2_DB", str(tmp_path / "ui.db"))
    monkeypatch.setenv("CS2_ARTIFACTS", str(tmp_path / "artifacts"))
    with database()() as session:
        import_csv(session, generate(tmp_path / "ui.csv", count=12), demo=True)
        train(session, demo=True)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app/streamlit_app.py", default_timeout=30).run()
    assert not app.exception
    app.sidebar.toggle[0].set_value(True).run()
    for page in ("Dashboard", "Predictions", "History", "Settings"):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
        assert not app.error, page
        if page == "Predictions":
            next(b for b in app.button if b.label == 'Рассчитать и сохранить прогноз').click().run()
            assert not app.exception
            assert not app.error
            assert app.success
    with database()() as session:
        assert session.scalar(select(func.count()).select_from(Prediction)) == 1

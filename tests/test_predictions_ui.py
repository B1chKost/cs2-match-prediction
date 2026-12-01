from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import func, select
from streamlit.testing.v1 import AppTest

from app.predictions_ui import explanation_data
from cs2_predictor.db import Match, Odds, Prediction, database
from cs2_predictor.features import build_features
from cs2_predictor.ingest import import_rows
from cs2_predictor.modeling import forecast
from cs2_predictor.service import market
from cs2_predictor.tiers import eligible_matches

APP = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"


def test_map_view_before_and_after_veto(ui_database,tmp_path,monkeypatch):
    import json
    with database()() as session:
        match=session.scalar(select(Match).where(Match.status=='not_started'))
        fixture=dict(id=match.source_key,series_id=match.source_key,start=match.start,
                     team_a='A',team_b='B',team_a_name='Alpha',team_b_name='Beta',best_of=3)
    maps=['de_nuke','de_mirage','de_inferno']
    bundle=dict(fixtures=[fixture],history=[],records=[dict(map_name=m) for m in maps],
                series=[dict(id='rlin:1',event='Test Cup',start='2026-01-01T00:00:00Z')],
                map_catalog=[dict(series_id='rlin:1',map_name=m) for m in maps])
    path=tmp_path/'bundle.json';path.write_text(json.dumps(bundle))
    monkeypatch.setenv('CS2_MAP_BUNDLE',str(path))
    app=AppTest.from_file(APP,default_timeout=30).run()
    app.sidebar.toggle[0].set_value(True).run()
    pages = app.sidebar.radio[0].options
    assert pages.index('Map Predictions') < pages.index('Live-карта')
    app.sidebar.radio[0].set_value('Map Predictions').run()
    assert not app.exception and not app.error
    assert len(app.dataframe[0].value)==3 and not app.metric
    next(x for x in app.multiselect if x.label.startswith('Сыгранные')).set_value(maps).run()
    assert not app.exception and app.metric[0].value=='50.0%'
    # Fitted route must use the selected artifact service, not a silent rating.
    (tmp_path/'selected_model.joblib').write_bytes(b'test-service-marker')
    (tmp_path/'report.json').write_text(json.dumps({'selected_model':'C_catboost'}))
    from app.maps_ui import pool_predictions
    predicted=pool_predictions(fixture,maps,[],pd.Timestamp.now(tz='UTC').isoformat())
    for r in predicted:r.update(team_a=.7,team_b=.3)
    monkeypatch.setattr('cs2_predictor.map_training.predict_maps',lambda *args,**kwargs:predicted)
    app.run()
    assert not app.exception and app.metric[0].value=='78.4%'
    assert app.dataframe[0].value['Alpha'].tolist()==['70.0%']*3


@pytest.fixture
def ui_database(tmp_path, monkeypatch):
    path = tmp_path / "predictions.db"
    monkeypatch.setenv("CS2_DB", str(path))
    monkeypatch.setenv("CS2_ARTIFACTS", str(tmp_path / "artifacts"))
    now = pd.Timestamp.now(tz="UTC")
    rows = []
    for i in range(12):
        start = now - pd.Timedelta(days=20-i)
        rows.append(dict(id=f"past-{i}", team_a_id="alpha", team_b_id="beta",
                         team_a_name="Alpha", team_b_name="Beta", start=start.isoformat(),
                         end=(start + pd.Timedelta(hours=2)).isoformat(), status="finished",
                         winner_id="alpha" if i % 2 == 0 else "beta", best_of=3,
                         tournament_id="cup", tournament_name="UI Cup", tournament_tier="B"))
    rows.append({**rows[-1], "id": "future", "status": "not_started", "winner_id": "", "end": "",
                 "start": (now + pd.Timedelta(days=2)).isoformat()})
    with database()() as session:
        import_rows(session, rows, source="uitest", demo=True)
    return path


def predictions_app():
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.sidebar.toggle[0].set_value(True).run()
    app.sidebar.radio[0].set_value("Predictions").run()
    assert not app.exception
    assert not app.error
    return app


def test_cards_explanation_chart_and_technical_details(ui_database):
    with database()() as session:
        match = session.scalar(select(Match).where(Match.status == "not_started"))
        p, _, version, _, _ = forecast(session, match)
        frame, teams = explanation_data(session, match)
        reference = build_features(eligible_matches(session, True), [match]).iloc[0]
        assert teams["a"]["elo"] - teams["b"]["elo"] == pytest.approx(reference.elo_diff)
        assert teams["a"]["count"] == teams["b"]["count"] == 12
        assert frame.wr5_a == reference.wr5_a
        assert frame.rest_a == reference.rest_a
    app = predictions_app()
    assert not app.json
    assert [(m.label, m.value) for m in app.metric] == [("Alpha", f"{p:.1%}"), ("Beta", f"{1-p:.1%}")]
    assert len(app.image) == 1
    assert any("Elo Rating" in item.value for item in app.subheader)
    details = next(block for block in app.expander if block.label == "Технические детали")
    assert any(version in item.value for item in details.text)
    assert all(version not in item.value for item in app.caption)
    assert any(block.label == "Почему такой прогноз?" for block in app.expander)
    assert any(item.value == "Сравнение моделей" for item in app.subheader)
    assert not any(block.label == "Сравнение моделей" for block in app.expander)
    comparison = next(item.value for item in app.dataframe if "Диагностика" in item.value.columns)
    assert comparison["Модель"].tolist() == ["Elo Rating", "Logistic Regression", "CatBoost"]
    assert comparison.iloc[1]["P(Alpha)"] == comparison.iloc[2]["P(Alpha)"] == "Недоступно"
    assert "BO1/BO3/BO5" in comparison.iloc[0]["Диагностика"]
    assert any("не используются Elo" in item.value for item in app.markdown)
    assert any("не являются самостоятельными" in item.value for item in app.caption)
    history, form = app.dataframe[0].value, app.dataframe[1].value
    assert history.iloc[1]["Alpha"] == "12"
    assert "Win rate — последние 20" in form["Показатель"].tolist()
    assert "Отдых, дней" in form["Показатель"].tolist()


@pytest.mark.parametrize("model,label", [("logistic", "Logistic Regression"), ("catboost", "CatBoost")])
def test_ml_labels_and_actual_feature_section(ui_database, monkeypatch, model, label):
    monkeypatch.setattr("app.predictions_ui.forecast", lambda *args: (.6, model, "ui-test-version", "", None))
    app = predictions_app()
    assert any(label in item.value for item in app.subheader)
    assert any("Признаки активной ML-модели" in item.value for item in app.markdown)
    assert not any("не используются Elo" in item.value for item in app.markdown)
    assert any("вес ML — 60%" in item.value for item in app.info)


def test_cold_team_has_no_invented_observed_stats(ui_database):
    with database()() as session:
        match = session.scalar(select(Match).where(Match.status == "not_started"))
        # Use an identified team with zero eligible results, without training anything.
        from cs2_predictor.db import Team
        cold = Team(source_key="demo:uitest:cold", name="New Team")
        session.add(cold)
        session.flush()
        match.team_b = cold.id
        session.commit()
    app = predictions_app()
    assert any("Elo Rating" in item.value for item in app.subheader)
    assert any("Недостаточная история" in item.value for item in app.warning)
    assert app.dataframe[0].value.iloc[1]["New Team"] == "0"
    assert set(app.dataframe[1].value["New Team"]) == {"Нет истории"}


def test_market_table_warning_and_save_use_original_service(ui_database):
    app = predictions_app()
    assert not any("10 процентных" in item.value for item in app.warning)
    with database()() as session:
        match = session.scalar(select(Match).where(Match.status == "not_started"))
        p, *_ = forecast(session, match)
        assert session.scalar(select(func.count()).select_from(Prediction)) == 0
    app.number_input[0].set_value(1.1).run()
    app.number_input[1].set_value(10.0).run()
    expected = market(p, 1.1, 10.0)
    table = next(item.value for item in app.dataframe if "Разница, п.п." in item.value.columns)
    assert list(table.columns) == ["Команда", "Вероятность букмекера без маржи", "Вероятность модели", "Разница, п.п.", "Теоретический EV"]
    assert table.iloc[0]["Вероятность букмекера без маржи"] == f"{expected['a']['no_vig']:.1%}"
    assert table.iloc[0]["Разница, п.п."] == f"{expected['a']['difference']*100:+.1f}"
    assert table.iloc[0]["Теоретический EV"] == f"{expected['a']['ev']:+.1%}"
    assert any("не рекомендация ставки" in item.value for item in app.warning)
    with database()() as session:
        assert session.scalar(select(func.count()).select_from(Odds)) == 0
    next(b for b in app.button if b.label == 'Рассчитать и сохранить прогноз').click().run()
    assert not app.exception
    assert not app.error
    assert app.success
    with database()() as session:
        prediction = session.scalar(select(Prediction))
        odds = session.scalar(select(Odds))
        assert prediction.probability_a == p
        assert prediction.model_name == "elo"
        assert prediction.created_at and odds.captured_at
        assert odds.odds_a == 1.1 and odds.odds_b == 10.0


def test_csv_populates_form_without_saving_and_preserves_capture_on_save(ui_database):
    from app.odds_import import quote_template
    from cs2_predictor.db import utcnow
    captured = utcnow()
    with database()() as session:
        match = session.scalar(select(Match).where(Match.status == 'not_started'))
        text = quote_template(match.source_key, 'Alpha', 'Beta', 3)
    lines = text.splitlines()
    values = lines[1].split(',')
    values[-4:] = ['1.8', '2.1', 'CSV Book', captured]
    text = lines[0] + '\n' + ','.join(values) + '\n'
    app = predictions_app()
    assert any(item.label == 'Вставить CSV' for item in app.text_area)
    app.text_area[0].set_value(text)
    next(b for b in app.button if b.label == 'Применить CSV').click().run()
    assert not app.exception and not app.error
    assert [n.value for n in app.number_input] == [1.8, 2.1]
    with database()() as session:
        assert session.scalar(select(func.count()).select_from(Odds)) == 0
        assert session.scalar(select(func.count()).select_from(Prediction)) == 0
    next(b for b in app.button if b.label == 'Рассчитать и сохранить прогноз').click().run()
    assert not app.exception and not app.error
    with database()() as session:
        odds = session.scalar(select(Odds))
        assert odds.odds_a == 1.8 and odds.odds_b == 2.1 and odds.bookmaker == 'CSV Book'
        assert pd.Timestamp(odds.captured_at) == pd.Timestamp(captured)


def test_invalid_csv_leaves_previous_inputs_and_database_untouched(ui_database):
    app = predictions_app()
    assert any(item.label == 'Вставить CSV' for item in app.text_area)
    app.text_area[0].set_value('not,a,quote')
    next(b for b in app.button if b.label == 'Применить CSV').click().run()
    assert not app.exception and app.error
    assert [n.value for n in app.number_input] == [2., 2.]
    with database()() as session:
        assert session.scalar(select(func.count()).select_from(Odds)) == 0
        assert session.scalar(select(func.count()).select_from(Prediction)) == 0

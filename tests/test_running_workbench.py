from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import workbench_forecast as forecast


@pytest.mark.fast
def test_workbench_page_loads_with_previous_forecast_module(monkeypatch):
    import runpy
    from pathlib import Path

    monkeypatch.delattr(forecast, 'fixture_for_target', raising=False)
    old_preview = lambda collector, key: None
    monkeypatch.setattr(forecast, 'preview', old_preview)
    page = runpy.run_path(str(Path(__file__).resolve().parents[1]/'app/match_workbench.py'))
    assert page['preview'] is not old_preview
    assert page['fixture_for_target'] is forecast.fixture_for_target


@pytest.mark.fast
def test_recover_fixture_checks_saved_target():
    raw = dict(id=12, number_of_games=3, opponents=[{'opponent': {'id': n}} for n in (7, 9)])
    target = dict(source_key='pandascore:12', team_a=17, team_b=19, best_of=3, start='2030-01-01T12:00Z')
    state = {'cache': {'upcoming': [raw], 'available_at': '2030-01-01T08:00Z'}}
    collector = SimpleNamespace(normalized_target=lambda *args: target)
    fixture = forecast.fixture_for_target(collector, state, target)
    assert fixture == dict(raw, begin_at=target['start'])
    with pytest.raises(ValueError):
        forecast.fixture_for_target(collector, state, dict(target, team_b=18))


@pytest.mark.fast
def test_live_cache_survives_new_session_and_separates_reschedules(tmp_path):
    from app.live_forecast_store import cached_forecast
    db = tmp_path/'views.db'
    raw = dict(id=12, begin_at='2030-01-01T00:00Z', number_of_games=3,
               opponents=[{'opponent': {'id': i}} for i in (5, 8)])
    calls = []
    def calculate():
        calls.append(1)
        return {'as_of': raw['begin_at'], 'maps': {'nuke': .52}, 'inputs': {'x': None}}
    view = cached_forecast(db, raw, 'v1', calculate)
    assert cached_forecast(db, raw, 'v1', calculate) == view
    assert calls == [1]
    raw['opponents'].reverse()
    cached_forecast(db, raw, 'v1', calculate)
    raw['begin_at'] = '2030-01-02T00:00Z'
    cached_forecast(db, raw, 'v1', calculate)
    cached_forecast(db, raw, 'v2', calculate)
    assert len(calls) == 4


@pytest.mark.fast
def test_open_live_does_not_forecast_before_match_selection(monkeypatch):
    from app import match_workbench as page
    from streamlit.testing.v1 import AppTest
    raw = dict(id=12, status='running', begin_at='2030-01-01T00:00Z', number_of_games=3,
               opponents=[{'opponent': {'id': i, 'name': str(i)}} for i in (5, 8)])
    monkeypatch.setattr(page, 'PandaScore', lambda: SimpleNamespace(request=lambda *a: [raw]))
    monkeypatch.setattr(page, 'FocusCollector', lambda *a, **kw: pytest.fail('unexpected automatic inference'))
    app = AppTest.from_string("from app.match_workbench import render_workbench\nrender_workbench('Live-карта')").run()
    assert not app.exception and app.selectbox[0].value is None


@pytest.mark.fast
def test_live_page_reopens_from_sqlite_and_saves_displayed_snapshot(monkeypatch):
    import json
    import sqlite3
    from app import match_workbench as page
    from streamlit.testing.v1 import AppTest
    raw = dict(id=12, status='running', begin_at='2026-11-24T00:00Z', number_of_games=3,
               opponents=[{'opponent': {'id': i, 'name': str(i)}} for i in (5,8)])
    calls = []
    def calculate(collector, fixture):
        calls.append(fixture['id'])
        return dict(as_of=fixture['begin_at'], target=dict(source_key='pandascore:12', best_of=3),
                    names=['5','8'], maps={'nuke': {page.MAP_MODEL: .52}})
    monkeypatch.setattr(page, 'PandaScore', lambda: SimpleNamespace(request=lambda *a: [raw]))
    monkeypatch.setattr(page, 'workbench_collector', lambda: None)
    monkeypatch.setattr(page, 'running_view', calculate)
    for _ in range(2):
        app = AppTest.from_string("from app.match_workbench import render_workbench\nrender_workbench('Live-карта')").run()
        app.selectbox[0].select('pandascore:12').run()
        assert not app.exception
    assert calls == [12]
    next(b for b in app.button if b.label == 'Сохранить live-прогноз').click().run()
    assert not app.exception
    with sqlite3.connect(page.forecast_db()) as conn:
        record = json.loads(conn.execute('SELECT payload FROM live_snapshots').fetchone()[0])
    assert (record['match'], record['map'], record['prior'], record['score']) == ('pandascore:12','nuke',.52,[0,0])


@pytest.mark.fast
def test_running_match_uses_actual_start_and_original_team_order(monkeypatch):
    collector = SimpleNamespace(team=lambda i: -i, state=lambda: {},
                                clock=lambda: pd.Timestamp("2030-01-02T14:00Z"),
                                protocol={"frozen_at": "2030-01-01T00:00Z"})
    raw = dict(id=42, status="running", begin_at="2030-01-02T12:00Z",
               scheduled_at="2030-01-02T11:00Z", number_of_games=3,
               opponents=[{"opponent": {"id": i, "name": n}} for i, n in [(8, "Bears"), (3, "Foxes")]])
    monkeypatch.setattr(forecast, "model_view", lambda c,s,k,item,at: (item, at))
    item, cutoff = forecast.running_view(collector, raw)
    assert cutoff == pd.Timestamp(raw["begin_at"])
    assert item["names"] == ["Bears", "Foxes"]
    assert (item["target"]["team_a"], item["target"]["team_b"]) == (-8, -3)
    with pytest.raises(ValueError):
        forecast.running_view(collector, dict(raw, begin_at=None))


@pytest.mark.fast
def test_shared_map_rows_match_individual_maps():
    import numpy as np
    target = dict(series_id='new', start='2030-01-03T00:00Z', team_a='A', team_b='B')
    base = dict(id='s1', series_id='old', ended_at='2030-01-01T00:00Z', available_at='2030-01-02T00:00Z',
                team_a='A', team_b='B', team_a_win=1, map_name='nuke', qc_passed=True)
    history = [dict(base, source_kind='pandascore', team_a_win=0), dict(base, source_kind='rlin_map')]
    rows = forecast.map_rows(target, history, SimpleNamespace(maps_=['nuke','mirage'], schema_='test'))
    for row in rows:
        expected = {**forecast.combined_features(row,history), **forecast.partial_map_features(row,history),
                    **forecast.source_adr_features(row,history)}
        assert row['features'].keys() == expected.keys()
        for key, value in expected.items():
            np.testing.assert_equal(row['features'][key], value)


@pytest.mark.fast
def test_live_snapshot_is_idempotent_and_has_no_synthetic_label(tmp_path):
    import json
    import sqlite3
    from app.live_forecast_store import save_live_snapshot
    db = tmp_path/'cache.sqlite'
    state = dict(match='pandascore:12', map='nuke', score=[2,4], p_a=.35)
    save_live_snapshot(db, state)
    save_live_snapshot(db, state)
    with sqlite3.connect(db) as connection:
        rows = connection.execute('SELECT created_at,payload FROM live_snapshots').fetchall()
    assert len(rows) == 1 and pd.Timestamp(rows[0][0]).tzinfo is not None
    assert json.loads(rows[0][1]) == state

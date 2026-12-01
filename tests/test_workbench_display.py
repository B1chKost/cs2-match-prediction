import pytest
from streamlit.testing.v1 import AppTest

from app import match_workbench as page


@pytest.mark.fast
def test_veto_updates_series_prices_for_selected_map_owner():
    app = AppTest.from_string(
        "from app.match_workbench import veto_panel, MAP_MODEL\n"
        "veto_panel(['Alpha','Bravo'], 3, {m:{MAP_MODEL:.5} for m in ['nuke','mirage','dust2']}, 'test')"
    ).run()
    assert not app.exception
    app.multiselect[0].set_value(['nuke','mirage','dust2']).run()
    app.number_input[0].set_value(10.).run()
    app.selectbox[0].select('Alpha').run()
    assert app.dataframe[-1].value.iloc[0]['Кэф. A'] == '1.82'
    app.selectbox[0].select('Bravo').run()
    assert app.dataframe[-1].value.iloc[0]['Кэф. A'] == '2.22'


@pytest.mark.fast
def test_prematch_retry_after_write_failure(monkeypatch):
    import sqlite3
    from types import SimpleNamespace

    match = dict(names=['A', 'B'], target={'best_of': 3, 'start': '2030-01-02'},
                 focus={'eligible': False, 'rank_a': None, 'rank_b': None}, study_eligible=False)
    view = dict(match, fixture={}, as_of='2030-01-01', both_vrs=False,
                series={page.SERIES_MODEL: .55}, maps={'nuke': {page.MAP_MODEL: .51}})
    collector = SimpleNamespace(state=lambda: {'cache': {'available_at': '2030-01-01'}}, clock=lambda: None)
    monkeypatch.setattr(page, 'workbench_collector', lambda: collector)
    monkeypatch.setattr(page, 'upcoming', lambda *args: {'match': match})
    previews = []
    monkeypatch.setattr(page, 'preview', lambda *args: previews.append(1) or view)
    writes = []
    def save(*args):
        writes.append(args[-1])
        if len(writes) == 1:
            raise sqlite3.OperationalError('database is locked')
    monkeypatch.setattr(page, 'save_prematch', save)
    app = AppTest.from_string('from app.match_workbench import render_workbench\nrender_workbench()').run()
    app.button[0].click().run()
    assert not app.exception and app.dataframe
    assert 'database is locked' in app.warning[0].value
    next(b for b in app.button if b.label == 'Повторить сохранение').click().run()
    assert not app.exception and not app.warning
    assert writes == [view, view] and previews == [1]


@pytest.mark.fast
def test_saved_fixture_has_one_prediction_per_target(monkeypatch):
    from types import SimpleNamespace

    match = dict(names=['Alpha', 'Bravo'], target={'best_of': 3, 'start': '2030-01-02'},
                 focus={'eligible': True, 'rank_a': 10, 'rank_b': 20}, study_eligible=False)
    collector = SimpleNamespace(state=lambda: {'cache': {'available_at': '2030-01-01'}}, clock=lambda: None)
    monkeypatch.setattr(page, 'FocusCollector', lambda *a, **kw: collector)
    monkeypatch.setattr(page, 'upcoming', lambda *a: {'fixture': match})
    app = AppTest.from_string('from app.match_workbench import render_workbench\nrender_workbench()')
    app.session_state['workbench_previews'] = {'fixture': dict(
        match, both_vrs=True, as_of='2030-01-01', series={'VRS': .51, 'Ансамбль VRS + контроль': .53},
        maps={'de_nuke': {'Контроль карты': .48, 'Ансамбль VRS + CatBoost': .59}})}
    app.run()
    assert not app.exception
    assert not any(widget.label == 'Режим' for widget in app.radio)
    assert list(app.dataframe[0].value['Победа A · Alpha']) == ['53.0%']
    assert list(app.dataframe[-1].value['Победа A · Alpha']) == ['59.0%']
    monkeypatch.setattr(page, 'PandaScore', lambda: SimpleNamespace(request=lambda *args: []))
    saved = app.session_state['workbench_previews']
    app = AppTest.from_string("from app.match_workbench import render_workbench\nrender_workbench('Live-карта')")
    app.session_state['workbench_previews'] = saved
    app.run()
    app.selectbox[0].select('fixture').run()
    assert not app.exception
    assert len(app.selectbox) == 12  # match, map and both teams' five weapons
    assert sum('Loss bonus' in field.label for field in app.number_input) == 2
    assert list(app.dataframe[0].value['Победа A · Alpha']) == ['59.0%']


@pytest.mark.fast
def test_equal_buy_uses_team_cash_and_loss_bonus_without_weapons():
    app = AppTest.from_string(
        "from app.match_workbench import live_panel\nlive_panel(['Alpha', 'Bravo'], .5, 'totals', show_economy=True)"
    ).run()
    app.checkbox[1].check().run()
    assert not app.selectbox
    app.number_input[2].set_value(10000)
    app.number_input[4].set_value(1000)
    app.run()
    assert float(app.dataframe[0].value.iloc[0]['Победа A · Alpha'][:-1]) > 50
    for field, amount in zip(app.number_input[2:], [10000, 3400, 1000, 1400], strict=True):
        field.set_value(amount)
    app.run()
    assert not app.exception
    row = app.dataframe[0].value.iloc[0]
    assert row['Модель'] == 'Счёт и экономика · равная закупка'
    assert float(row['Победа A · Alpha'][:-1]) > 50
    app.number_input[0].set_value(1).run()
    assert all(field.value is None for field in app.number_input[2:])


@pytest.mark.fast
def test_live_economy_replaces_single_forecast_for_current_score():
    app = AppTest.from_string(
        "from app.match_workbench import live_panel\nlive_panel(['Alpha', 'Bravo'], .5, 'live_test')"
    ).run()
    app.number_input[0].set_value(5)
    app.number_input[1].set_value(5)
    app.run()
    assert list(app.dataframe[0].value['Победа A · Alpha']) == ['50.0%']
    app.checkbox[0].check().run()
    assert len(app.selectbox) == 10
    for i, selector in enumerate(app.selectbox):
        selector.select('AK-47' if i < 5 else 'Glock-18')
    for field in app.number_input[2:]:
        field.set_value(1900)
    app.run()
    assert not app.exception
    assert len(app.dataframe) == 1
    assert float(app.dataframe[0].value['Победа A · Alpha'][0][:-1]) > 50
    app.number_input[0].set_value(6).run()
    assert all(w.value is None for w in app.selectbox)
    assert app.dataframe[0].value['Модель'][0] == 'По счёту, равный шанс раунда'


@pytest.mark.fast
def test_saved_match_can_record_a_freeze_and_final_score(monkeypatch, tmp_path):
    from scripts import live_economy_journal
    from scripts.live_map_economy import TeamEconomy

    target = dict(source_key='pandascore:42', team_a=101, team_b=102, start='2025-01-02T12:00Z')
    context = (target, 'de_cache', '2025-01-02T11:30Z')
    sides = [TeamEconomy(('AK-47',)*5, (700,)*5, 1400),
             TeamEconomy(('Glock-18',)*5, (600,)*5, 1900)]
    monkeypatch.setattr(page, 'economy_panel', lambda *args: sides)
    monkeypatch.setattr(page, 'ECONOMY_JOURNAL', tmp_path, raising=False)
    app = AppTest.from_string(
        "from app.match_workbench import live_panel\n"
        f"live_panel(['Alpha', 'Bravo'], .58, 'observed', observation={context!r})"
    ).run()
    assert not app.exception
    app.number_input[0].set_value(3)
    app.number_input[1].set_value(3)
    app.run()
    app.checkbox[0].check().run()
    app.button[0].click().run()
    assert not app.exception
    assert live_economy_journal.EconomyStudy(tmp_path).summary()['pending_maps'] == 1
    app.number_input[0].set_value(13)
    app.number_input[1].set_value(8)
    app.run()
    app.button[0].click().run()
    assert not app.exception
    assert live_economy_journal.EconomyStudy(tmp_path).summary()['by_round'][0]['maps'] == 1


@pytest.mark.fast
def test_economy_result_can_be_closed_from_new_session(monkeypatch, tmp_path):
    from scripts.live_economy_journal import EconomyStudy
    from scripts.live_map_economy import TeamEconomy

    target = dict(source_key='pandascore:43', team_a=101, team_b=102, start='2025-01-02T12:00Z')
    side = TeamEconomy(('AK-47',)*5, (700,)*5, 1400)
    journal = EconomyStudy(tmp_path)
    journal.record(target, 'de_cache', '2025-01-02T11:30Z', .58, (3, 3), [side, side], '2025-01-02T12:20Z')
    monkeypatch.setattr(page, 'ECONOMY_JOURNAL', tmp_path)
    app = AppTest.from_string(
        "from app.match_workbench import economy_results_panel\neconomy_results_panel()"
    ).run()
    assert not app.exception
    app.number_input[0].set_value(13)
    app.number_input[1].set_value(8)
    app.run()
    app.button[0].click().run()
    assert not app.exception
    assert journal.summary()['by_round'][0]['maps'] == 1
    assert len(app.selectbox) == 0

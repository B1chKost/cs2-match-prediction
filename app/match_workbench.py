"""Match forecasts and explicit research observations in Streamlit."""
from datetime import datetime, timezone
from dataclasses import asdict
from hashlib import sha256
from math import log
import json
import os
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from app.odds_import import parse_quote_csv
from app.hud_panel import buy_label, hud_panel
from app.live_forecast_store import cached_forecast, fixture_key, save_live_snapshot, save_prematch
from scripts.live_economy_journal import CHECKPOINTS, EconomyStudy
from scripts.live_map_economy import (MAX_CASH, SCHEMA, WEAPON_POWER, TeamEconomy, economy_probability,
                                      equipment_probability, parse_economy)
from scripts.live_map_score import map_probability
from scripts.top60_runtime import JOURNAL, ROOT, STUDY, advancing_clock
from scripts.vrs_top60_watch import FocusCollector, source_envelope
from scripts import workbench_forecast

# A long-lived Streamlit process can retain the forecast module from before
# the fixture-aware preview was introduced, even after reloading this page.
if not hasattr(workbench_forecast, 'fixture_for_target'):
    from importlib import reload
    reload(workbench_forecast)
from scripts.workbench_forecast import fixture_for_target, preview, running_view, upcoming
from cs2_predictor.ingest import PandaScore
from cs2_predictor.maps import series_probability
from cs2_predictor.service import market

SERIES_MODEL = 'Ансамбль VRS + контроль'
MAP_MODEL = 'Ансамбль VRS + CatBoost'
ECONOMY_JOURNAL = ROOT / 'data/prospective_live_economy_20261119_v1'


def forecast_db():
    return Path(os.environ.get('CS2_LIVE_FORECAST_DB', ROOT/'data/live_forecasts.sqlite'))


def forecast_version():
    digest = sha256((STUDY/'protocol.json').read_bytes())
    scale = ROOT/'reports/vrs_residual_maps_20261117_v1/run/map_fold3_vrs_scale.joblib'
    digest.update(scale.read_bytes())
    return 'workbench-start-v1:' + digest.hexdigest()


def workbench_collector():
    if 'prematch_collector' not in st.session_state:
        st.session_state['prematch_collector'] = FocusCollector(STUDY, JOURNAL, clock=advancing_clock())
    return st.session_state['prematch_collector']


def paired_scores(outcomes):
    eligible = [r for r in outcomes if r['eligible_primary']]
    results = {}
    for scope, rows in [('all', eligible), ('market', [r for r in eligible if r['market_p'] is not None])]:
        result = {'n': len(rows)}
        if rows:
            models = ['control', 'candidate'] + (['market'] if scope == 'market' else [])
            for model in models:
                loss = [-log(max(1e-15, r[model+'_p'] if r['y'] else 1-r[model+'_p'])) for r in rows]
                result[model] = sum(loss) / len(rows)
        results[scope] = result
    return results


def prices(name, p, names):
    st.dataframe([{'Модель': name, f'Победа A · {names[0]}': f'{p:.1%}',
                   f'Победа B · {names[1]}': f'{1-p:.1%}',
                   'Кэф. A': f'{1/p:.2f}' if p else '—',
                   'Кэф. B': f'{1/(1-p):.2f}' if p < 1 else '—'}], hide_index=True)


def veto_panel(names, best_of, maps, key):
    with st.expander('Прогноз серии по выбранным картам и пикам'):
        selected = st.multiselect(f'Карты в порядке игры · BO{best_of}', list(maps),
                                  max_selections=best_of, key=f'veto_maps_{key}')
        if len(selected) != best_of:
            st.caption(f'Для расчёта выберите {best_of} карт. Выбрано: {len(selected)}.')
            return
        bonus = st.number_input('Прибавка к шансу пикера на своей карте, п.п.', 0., 100., 0., .5,
                                key=f'veto_bonus_{key}', help='Ручное допущение. Величина бонуса на истории не подтверждена.')
        chances, rows = [], []
        for name in selected:
            owner = st.selectbox(f'Чей пик · {name}', ['Без поправки / decider', *names],
                                 key=f'veto_owner_{key}_{name}')
            base = maps[name][MAP_MODEL]
            change = {names[0]: bonus, names[1]: -bonus}.get(owner, 0.) / 100
            p = min(1., max(0., base + change))
            chances.append(p)
            rows.append({'Карта': name, 'Пик': owner, f'{names[0]} до поправки': f'{base:.1%}',
                         f'{names[0]} после': f'{p:.1%}', f'{names[1]} после': f'{1-p:.1%}'})
        st.dataframe(rows, hide_index=True)
        st.caption('Коэффициенты без маржи при условии выбранных карт и независимых исходов карт.')
        prices('Серия после veto', series_probability(chances), names)


def series_price_panel(names, p, key):
    st.subheader('Линия букмекера на победителя серии')
    odds = [column.number_input(f'Коэффициент на {name}', min_value=1.001, value=None,
                                step=.01, format='%.3f', key=f'price_{key}_{i}')
            for i, (column, name) in enumerate(zip(st.columns(2), names))]
    if None in odds:
        st.caption('Введите обе десятичные цены одной линии, чтобы сравнить фаворита и андердога.')
        return
    comparison = market(p, *odds)
    rows = []
    for i, side in enumerate(('a', 'b')):
        result = comparison[side]
        role = 'Равная линия' if odds[0] == odds[1] else ('Фаворит' if odds[i] < odds[1-i] else 'Андердог')
        rows.append({'Роль': role, 'Команда': names[i], 'Цена БК': odds[i],
                     'Цена модели': f"{1/result['model']:.3f}" if result['model'] else '∞',
                     'Шанс модели': f"{result['model']:.1%}", 'Рынок без маржи': f"{result['no_vig']:.1%}",
                     'Разница, п. п.': round(100*result['difference'], 2), 'EV': f"{result['ev']:+.2%}",
                     'По цене': 'Положительный EV' if result['ev'] > 1e-12 else 'Пропуск'})
    st.dataframe(rows, hide_index=True)
    st.caption('Для бумажного журнала рассматривай сторону с положительным EV: цена букмекера выше цены модели. '
               'EV показывает расчётный результат на единицу ставки.')


def economy_fields(name, key, initial):
    st.write(name)
    bonus = st.number_input('Loss bonus за следующее поражение, $ (необязательно)', min_value=0, max_value=MAX_CASH,
                            value=initial.loss_bonus if initial else None, step=100, key=key+'bonus')
    weapons, cash = [], []
    options = list(WEAPON_POWER)
    for i in range(5):
        gun, money = st.columns([2, 1])
        weapons.append(gun.selectbox(f'Оружие игрока {i+1}', options,
                                     index=options.index(initial.weapons[i]) if initial else None,
                                     key=f'{key}weapon{i}'))
        cash.append(money.number_input(f'Остаток игрока {i+1}, $', min_value=0, max_value=MAX_CASH,
                                       value=initial.cash[i] if initial else None, step=100, key=f'{key}cash{i}'))
    if None in (*weapons, *cash):
        return None
    return TeamEconomy(tuple(weapons), tuple(cash), bonus)


def economy_panel(names, score, key):
    st.caption('Снимок на конец закупки. Укажите основное оружие и деньги, оставшиеся после покупки.')
    template = dict(schema=SCHEMA, score=score, teams=[
        dict(name=name, loss_bonus=None, players=[dict(weapon=None, cash=None) for _ in range(5)])
        for name in names
    ])
    st.download_button('Шаблон экономики', json.dumps(template, ensure_ascii=False, indent=2),
                       file_name='cs2-live-economy.json', mime='application/json', key=key+'template')
    upload = st.file_uploader('Загрузить снимок экономики', type=['json'], key=key+'upload')
    initial = (None, None)
    if upload is not None:
        data = upload.getvalue()
        try:
            initial = parse_economy(data, names, score)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            key += sha256(data).hexdigest()
    sides = []
    for i, column in enumerate(st.columns(2)):
        with column:
            sides.append(economy_fields(names[i], f'{key}_{i}_', initial[i]))
    if None in sides:
        st.info('Заполните оружие и остаток денег для обеих команд. Пока прогноз учитывает счёт.')
        return None
    return sides


def live_panel(names, prior, key, observation=None, *, show_economy=False, archive=None):
    if hud_panel(names, prior, key, prices, archive=archive):
        return
    st.caption('Введите счёт после завершённого раунда. MR12, повторные овертаймы MR3. Коэффициенты рассчитаны без маржи.')
    left, right = st.columns(2)
    a = left.number_input(f'Раунды A · {names[0]}', min_value=0, step=1, key=key+'a')
    b = right.number_input(f'Раунды B · {names[1]}', min_value=0, step=1, key=key+'b')
    try:
        p = map_probability(a, b, prior, .5)
    except ValueError as exc:
        st.warning(str(exc))
        return
    if p in (0., 1.):
        st.success('Карта завершена. Победитель — '+names[0 if p else 1])
        if observation and st.button('Записать итог карты', key=key+'settle'):
            target, map_name, _ = observation
            try:
                EconomyStudy(ECONOMY_JOURNAL).settle(target, map_name, (a, b), datetime.now(timezone.utc))
            except (OSError, ValueError) as exc:
                st.warning(str(exc))
            else:
                st.success('Итог добавлен в журнал экономики.')
        return
    label = 'По счёту, равный шанс раунда'
    inputs = {}
    if st.checkbox('Учесть закупку и экономику', value=show_economy, key=key+'economy'):
        round_key = f'{key}_{a}_{b}_'
        equal = st.checkbox('Оружие неизвестно — считать закупку равной', key=round_key+'equal')
        if equal:
            sides = []
            for i, (col, team) in enumerate(zip(st.columns(2), names)):
                col.write(team)
                cash = col.number_input('Деньги команды после закупки, $', min_value=0,
                                        max_value=5*MAX_CASH, value=None, key=f'{round_key}total{i}')
                bonus = col.number_input('Loss bonus за следующее поражение, $ (необязательно)', min_value=0,
                                         max_value=MAX_CASH, value=None, key=f'{round_key}loss{i}')
                if cash is not None:
                    # The scenario uses the sum of cash and the difference in firepower only.
                    base, extra = divmod(cash, 5)
                    sides.append(TeamEconomy(('Без оружия',)*5, tuple(base + (j < extra) for j in range(5)), bonus))
            if len(sides) != 2:
                st.info('Введите деньги обеих команд. Пока учитывается только счёт и стартовый шанс.')
                sides = None
        else:
            method = st.radio('Данные закупки', ['По игрокам', 'Общая стоимость снаряжения'],
                              horizontal=True, key=round_key+'method')
            if method == 'Общая стоимость снаряжения':
                values = [column.number_input(f'Стоимость снаряжения · {name}, $', min_value=0,
                                              max_value=MAX_CASH, value=None, step=50, key=f'{round_key}gear{i}')
                          for i, (column, name) in enumerate(zip(st.columns(2), names))]
                for team, value in zip(names, values):
                    if value is not None:
                        st.caption(f'{team} · {buy_label(value)}')
                if None not in values:
                    p = equipment_probability(a, b, prior, *values)
                    label = 'Стоимость снаряжения · эксперимент'
                    inputs['equipment'] = values
                prices(label, p, names)
                if archive:
                    archive([a,b], p, label, inputs)
                return
            sides = economy_panel(names, (a, b), round_key)
        if sides is not None:
            p = economy_probability(a, b, prior, *sides)
            inputs['economy'] = [asdict(side) for side in sides]
            if any(side.loss_bonus is None for side in sides):
                st.caption('Бонус указан не для обеих команд. Разница резервов рассчитана по остаткам денег.')
            label = 'Счёт и экономика · равная закупка' if equal else 'Счёт и экономика · эксперимент'
            if observation and not equal and a+b in CHECKPOINTS and all(s.loss_bonus is not None for s in sides):
                st.caption('Записывайте закупку по ходу карты, пока следующий раунд ещё не начался.')
                if st.button('Записать текущую закупку', key=key+'record'):
                    target, map_name, forecast_at = observation
                    try:
                        EconomyStudy(ECONOMY_JOURNAL).record(target, map_name, forecast_at, prior, (a, b), sides,
                                                            datetime.now(timezone.utc), names=names)
                    except (OSError, ValueError) as exc:
                        st.warning(str(exc))
                    else:
                        st.success('Оба прогноза сохранены в журнале экономики.')
    prices(label, p, names)
    if archive:
        archive([a,b], p, label, inputs)


def economy_results_panel():
    if not ECONOMY_JOURNAL.is_dir():
        st.caption('Пока нет записанных закупок для сравнения.')
        return
    study = EconomyStudy(ECONOMY_JOURNAL)
    summary = study.summary()
    st.write(f"Карт без записанного итога: {summary['pending_maps']}")
    if summary['conflicted_maps']:
        st.warning(f"Контрольные точки конфликтуют на {summary['conflicted_maps']} картах.")
    if summary['by_round']:
        st.dataframe([{'После раунда': row['round'], 'Карт': row['maps'], 'Только счёт': row['score'],
                       'С экономикой': row['economy']} for row in summary['by_round']], hide_index=True)
    else:
        st.caption('Пока нет записанных закупок с итогами карт для сравнения.')
    pending = study.pending()
    if not pending:
        return

    def description(key):
        row = pending[key]
        return f"{' — '.join(row.get('names') or list(map(str, row['teams'])))} · {key}"

    key = st.selectbox('Карта без итога', sorted(pending), format_func=description)
    row = pending[key]
    match_id, map_name = key.rsplit(':', 1)
    target = dict(source_key=match_id, team_a=row['teams'][0], team_b=row['teams'][1])
    labels = row.get('names') or ['команда A', 'команда B']
    a, b = [column.number_input(f'Итог · {label}', min_value=0, step=1, key=f'{key}:final:{i}')
            for i, (label, column) in enumerate(zip(labels, st.columns(2)))]
    if st.button('Записать итог карты', key=key+':settle'):
        try:
            study.settle(target, map_name, (a, b), datetime.now(timezone.utc))
        except (OSError, ValueError) as exc:
            st.warning(str(exc))
        else:
            st.rerun()


def market_panel(collector, source_key, item):
    target, names = item['target'], item['names']
    with st.expander('Внести линию в сравнение топ-60'):
        st.caption('Укажите букмекера, время наблюдения и обе цены. Для парного сравнения импорт нужен до прогноза T−30, возраст линии — до 15 минут.')
        st.download_button('Шаблон для выбранного матча', collector.template(source_key), 'top60_quote.csv',
                           'text/csv', key='quote_download_'+source_key)
        with st.form('top60_csv_'+source_key):
            content = st.text_area('Строка и заголовок CSV')
            if st.form_submit_button('Импортировать в журнал'):
                try:
                    parse_quote_csv(content, match_id=source_key, team_a=names[0], team_b=names[1],
                                    best_of=target['best_of'], as_of=collector.clock(), start=target['start'])
                    with TemporaryDirectory() as tmp:
                        path = Path(tmp)/'quote.csv'
                        path.write_text(content, encoding='utf-8')
                        result = collector.import_quotes(path)
                    st.success(f"Добавлено записей: {result['imported']}")
                except ValueError as exc:
                    st.error(str(exc))


def render_workbench(section=None):
    st.header(section or 'Матч')
    saved = st.session_state.setdefault('workbench_previews', {})
    if section == 'Live-карта':
        if st.button('Обновить идущие матчи') or 'running_matches' not in st.session_state:
            try:
                rows = PandaScore().request('csgo/matches/running', {'per_page': 100})
                st.session_state['running_matches'] = {
                    'pandascore:'+str(r['id']): r for r in rows if r.get('status') == 'running'
                    and r.get('begin_at') and r.get('number_of_games') in (1, 3, 5)
                    and len([o for o in r.get('opponents', []) if o.get('opponent')]) == 2}
                if not st.session_state['running_matches']:
                    st.info('В ответе PandaScore нет подходящих идущих серий.')
            except (ValueError, RuntimeError) as exc:
                st.session_state.setdefault('running_matches', {})
                st.warning(str(exc))
        running = st.session_state.get('running_matches', {})
        choices = list(dict.fromkeys([*running, *saved, None]))
        def live_label(k):
            if k is None:
                return 'Ввести вероятность вручную'
            if k in running:
                return ' — '.join(o['opponent']['name'] for o in running[k]['opponents'])
            return ' — '.join(saved[k]['names'])
        selected = st.selectbox('Матч или сохранённый прогноз', choices, format_func=live_label,
                                index=choices.index(None))
        if selected is None:
            prior = st.number_input('Предматчевая вероятность победы A на этой карте, %',
                                    min_value=.1, max_value=99.9, value=50., step=.1) / 100
            live_panel(['Команда A', 'Команда B'], prior, 'manual_live', show_economy=True)
        else:
            stored = saved.get(selected)
            if selected in running and stored:
                raw = running[selected]
                # A fixture can be rescheduled or its opponents can change before start.
                import pandas as pd
                if ('fixture' not in stored or fixture_key(stored['fixture']) != fixture_key(raw)
                        or stored['names'] != [o['opponent']['name'] for o in raw['opponents']]
                        or stored['target']['best_of'] != raw['number_of_games']
                        or pd.Timestamp(stored['target']['start']) != pd.Timestamp(raw['begin_at'])
                        or pd.Timestamp(stored['as_of']) >= pd.Timestamp(raw['begin_at'])):
                    stored = None
            if stored:
                view = saved[selected]
            else:
                raw = running[selected]
                def calculate():
                    with st.spinner('Рассчитываю по истории до начала серии…'):
                        return running_view(workbench_collector(), raw)
                view = cached_forecast(forecast_db(), raw, forecast_version(), calculate)
                if 'focus' in view:
                    stored = view
            name = st.selectbox('Карта', list(view['maps']))
            prior = view['maps'][name][MAP_MODEL]
            origin = 'Предматчевый прогноз' if stored else 'Расчёт по истории к старту серии'
            st.caption(f"{origin} · {view['as_of']} · {view['names'][0]} {prior:.1%}")
            target = view['target']
            observation = (target, name, view['as_of']) if stored and target.get('source_key') else None
            def archive(score, p, method, inputs):
                if st.button('Сохранить live-прогноз', key='snapshot_'+selected+name):
                    save_live_snapshot(forecast_db(), dict(schema='live-map-snapshot-v1', version=forecast_version(),
                        match=selected, map=name, target=target, names=view['names'], prior=prior,
                        prior_as_of=view['as_of'], origin=origin, score=score, method=method, inputs=inputs, p_a=p))
                    st.success('Live-прогноз сохранён.')
            live_panel(view['names'], prior, 'live_'+selected+name, observation=observation,
                       show_economy=True, archive=archive)
        return

    prematch_panel(saved)


def prematch_panel(saved, *, dashboard=False):
    collector = workbench_collector()
    state = collector.state()
    matches = upcoming(collector, state, collector.clock())
    focus_only = st.checkbox('Только матчи с командой топ-60 VRS', value=False)
    choices = [k for k, v in matches.items() if not focus_only or v['focus']['eligible']]
    if not choices:
        st.info('В сохранённом расписании нет предстоящих матчей для выбранного фильтра.')
        return
    def label(k):
        v = matches[k]
        return f"{' — '.join(v['names'])} · BO{v['target']['best_of']} · {v['target']['start']}"

    source_key = st.selectbox('Предстоящий матч', choices, format_func=label)
    item = matches[source_key]
    st.caption(f"Расписание получено {state['cache']['available_at']}. Время указано в UTC.")
    cached = saved.get(source_key)
    errors = st.session_state.setdefault('prematch_save_errors', {})
    identity = ('team_a', 'team_b', 'best_of', 'start')
    if cached and any(item['target'].get(k) != cached['target'].get(k) for k in identity):
        del saved[source_key]
        errors.pop(source_key, None)
    write = False
    if source_key not in saved and st.button('Рассчитать прогноз', type='primary'):
        with st.spinner('Рассчитываю по доступной истории…'):
            saved[source_key] = preview(collector, source_key, state, item)
        write = True
    if source_key in errors:
        write = st.button('Повторить сохранение', key='retry_save_'+source_key)
    if write:
        view = saved[source_key]
        try:
            if 'fixture' not in view:
                view['fixture'] = fixture_for_target(collector, state, view['target'])
            save_prematch(forecast_db(), view['fixture'], forecast_version(), view)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError) as exc:
            errors[source_key] = f'{type(exc).__name__}: {exc}'
        else:
            errors.pop(source_key, None)
    if source_key in errors:
        st.warning(f'Прогноз доступен в этой сессии. Сохранение на диск не удалось: {errors[source_key]}')
        if write:
            st.rerun()
    if source_key in saved:
        v = saved[source_key]
        st.caption(f"Данные на {v['as_of']}. Коэффициенты моделей приведены без маржи.")
        ranks = [v['focus']['rank_'+side] for side in ('a', 'b')]
        snapshot = (v['focus'].get('snapshot_nominal_date') or '')[:10]
        if snapshot:
            st.caption(f"VRS на {snapshot} · " + ' · '.join(
                f"{name} — {rank}-е место" if rank else f"{name} — рейтинг неизвестен"
                for name, rank in zip(v['names'], ranks)))
        if not v['both_vrs']:
            st.info('Рейтинг VRS доступен не для обеих команд. Прогноз серии рассчитан по базовым моделям.')
        st.subheader('Победа в серии')
        prices(SERIES_MODEL, v['series'][SERIES_MODEL], v['names'])
        price_key = (source_key, *(v['target'].get(k) for k in identity))
        series_price_panel(v['names'], v['series'][SERIES_MODEL], price_key)
        st.subheader('Победа на выбранной карте')
        name = st.selectbox('Карта при условии, что она сыграна', list(v['maps']), key='premap_'+source_key)
        prices(MAP_MODEL, v['maps'][name][MAP_MODEL], v['names'])
        if not dashboard:
            veto_panel(v['names'], v['target']['best_of'], v['maps'], price_key)
        if dashboard:
            st.dataframe([{'Цель': scope, 'Модель': model, 'P(A)': p, 'P(B)': 1-p}
                          for scope, values in [('Серия', v['series']), (name, v['maps'][name])]
                          for model, p in values.items()], hide_index=True)
    if item['study_eligible'] and not dashboard:
        market_panel(collector, source_key, item)

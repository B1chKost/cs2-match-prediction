"""Streamlit clipboard import and per-frame review for the live map workbench."""
import base64
import binascii
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from app.live_hud import MAX_BYTES, hud_detail, read_hud, team_order, team_utility
from scripts.live_map_economy import TeamEconomy, WEAPON_POWER, economy_probability, equipment_probability
from scripts.live_map_score import map_probability

paste = components.declare_component('live_hud_paste', path=str(Path(__file__).with_name('hud_paste')))
UTILITY = {'he': 'HE', 'smoke': 'Дым', 'flash': 'Флеш', 'molotov': 'Молотов',
           'incendiary': 'Зажигательная', 'decoy': 'Ложная'}


def clipboard_image(key):
    value = paste(key=key+'paste', default=None)
    if not value:
        return None
    if not isinstance(value, str) or len(value) > (MAX_BYTES*4//3)+64:
        raise ValueError('Кадр слишком велик.')
    prefix, sep, data = value.partition(',')
    if not sep or prefix not in {'data:image/png;base64', 'data:image/jpeg;base64', 'data:image/webp;base64'}:
        raise ValueError('Неизвестный формат изображения.')
    try:
        return base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError('Не удалось получить изображение из буфера.') from exc


def _players(side, key):
    rows = [{'Ник': p['name'], 'Деньги, $': p['cash'], 'Оружие': p['weapon']} for p in side['players']]
    config = {'Ник': st.column_config.TextColumn(width=83), 'Деньги, $': st.column_config.NumberColumn(
        min_value=0, max_value=16000, step=1, format='%d', width=83), 'Оружие': st.column_config.SelectboxColumn(
        options=list(WEAPON_POWER), width=96)}
    frame = pd.DataFrame(rows).astype({'Деньги, $': 'Int64', **{c: 'string' for c in rows[0] if c != 'Деньги, $'}})
    return st.data_editor(frame, column_config=config, hide_index=True, key=key, height=216)


def _team_grenades(side, key):
    summary = side.get('utility') or team_utility(side['players'])
    st.markdown('**Гранаты команды**')
    if summary['unread_slots']:
        st.caption(f"Непрочитанных слотов на кадре: {summary['unread_slots']} из 20. "
                   "Показаны количества видимых гранат. Их можно уточнить.")
    row = {label: summary['counts'].get(kind, 0) for kind, label in UTILITY.items()}
    config = {label: st.column_config.NumberColumn(min_value=0, max_value=20, step=1, required=True)
              for label in row}
    edited = st.data_editor(pd.DataFrame([row]), column_config=config, hide_index=True, key=key)
    counts = {kind: int(edited.iloc[0][label]) for kind, label in UTILITY.items()}
    if sum(counts.values()) > 20:
        st.warning('Проверьте количество гранат перед сохранением: у команды 20 слотов.')
        return None
    return dict(counts=counts, ocr_unread_slots=summary['unread_slots'])


def buy_label(value):
    if value is None:
        return None
    if value < 5000:
        return 'Эко'
    return 'Частичная закупка' if value < 20000 else 'Полная закупка'


def _inputs(side, label, key):
    st.markdown(f'**{label} · {side["side"]}**')
    name = st.text_input('Команда на кадре', value=side['name'] or '', key=key+'team')
    score = st.number_input('Раунды', min_value=0, max_value=99, value=side['score'], step=1, key=key+'score')
    gear = st.number_input('Стоимость снаряжения команды, $ (необязательно)', min_value=0, max_value=100_000,
                           step=50, value=side['equipment'], key=key+'gear')
    bonus = st.number_input('Loss bonus за следующее поражение, $ (необязательно)', min_value=0, max_value=3400,
                            step=100, value=side['loss_bonus'], key=key+'bonus')
    if gear is not None:
        st.caption(f'По стоимости снаряжения · {buy_label(gear)}')
    st.selectbox('Тип закупки (вручную)', ['Эко', 'Форс', 'Частичная', 'Полная', 'Пистолетный раунд'],
                 index=None, key=key+'buy')
    players = _players(side, key+'players')
    economy = None
    if players[['Оружие', 'Деньги, $']].notna().all().all():
        economy = TeamEconomy(tuple(players['Оружие']), tuple(map(int, players['Деньги, $'])), bonus)
    return name.strip(), score, gear, economy, _team_grenades(side, key+'grenades')


def hud_panel(names, prior, key, display_prices, *, archive=None):
    st.markdown('**Скриншот трансляции PGL**')
    try:
        image = clipboard_image(key)
        if image is None:
            return False
        digest = sha256(image).hexdigest()
        cached = st.session_state.get(key+'ocr_frame')
        if cached is None or cached['digest'] != digest:
            started = perf_counter()
            cached = {'digest': digest}
            try:
                cached['hud'] = read_hud(image)
                cached['detail'] = hud_detail(image)
            except (ValueError, RuntimeError, OSError) as exc:
                cached['error'] = str(exc)
            cached['seconds'] = perf_counter()-started
            st.session_state[key+'ocr_frame'] = cached
        if 'error' in cached:
            st.warning(cached['error'])
            st.caption('Уберите кадр для ручного ввода или вставьте другой.')
            return True
    except ValueError as exc:
        st.warning(str(exc))
        return True
    hud = cached['hud']
    teams = hud['teams']
    if hud.get('text_error'):
        st.warning('Текстовый OCR недоступен. Поля можно заполнить вручную. '+hud['text_error'])
    frame_key = key+'_'+digest[:20]+'_'
    read_names = [team['name'] for team in teams]
    manual = key == 'manual_live'
    order = (0, 1) if manual else team_order(read_names, names)
    st.caption(f"Распознано за {cached['seconds']:.2f} с. Пустые ячейки можно заполнить. "
               "«Пусто» в слоте означает видимый свободный слот.")
    with st.expander('Сверить карточки и экономику с изображением'):
        st.image(cached['detail'])
    if hud['score_source'] == 'history':
        st.caption('Счёт прочитан по видимым отметкам побед в истории раундов.')
    if manual:
        st.caption('Предматчевая вероятность A относится к левой команде на скриншоте.')
    entries = {}
    for n, (column, i) in enumerate(zip(st.columns(2), order or (0, 1))):
        label = (('Слева', 'Справа')[i] if manual or order is None else names[n])
        with column:
            entries[i] = _inputs(teams[i], label, frame_key+str(i))
    if not manual:
        order = team_order([entries[i][0] for i in range(2)], names)
        if order is None:
            chosen = st.selectbox(f'Какая команда на кадре соответствует A · {names[0]}?',
                                  ['Слева', 'Справа'], index=None, key=frame_key+'order')
            if chosen is None:
                st.info('Проверьте названия команд и их порядок для выбранного матча.')
                return True
            order = (0, 1) if chosen == 'Слева' else (1, 0)
    left, right = (entries[i] for i in order)
    a, b = left[1], right[1]
    if a is None or b is None:
        st.info('Введите скрытый счёт, чтобы рассчитать прогноз карты.')
        return True
    try:
        p = map_probability(a, b, prior, .5)
    except ValueError as exc:
        st.warning(str(exc))
        return True
    labels = [left[0] or 'Команда A', right[0] or 'Команда B'] if manual else names
    if p in (0., 1.):
        st.success('Карта завершена. Победитель — '+labels[0 if p else 1])
        return True
    modes = ['Только счёт']
    if None not in (left[2], right[2]):
        modes.append('Стоимость снаряжения')
    if None not in (left[3], right[3]):
        modes.append('Оружие и деньги')
    mode = st.radio('Расчёт по кадру', modes, horizontal=True, key=frame_key+'mode')
    if mode == 'Стоимость снаряжения':
        p = equipment_probability(a, b, prior, left[2], right[2])
    elif mode == 'Оружие и деньги':
        p = economy_probability(a, b, prior, left[3], right[3])
        if left[3].loss_bonus is None or right[3].loss_bonus is None:
            st.caption('Бонус указан не для обеих команд. Разница резервов рассчитана по остаткам денег.')
    if mode != 'Только счёт':
        st.caption('Сценарий экономики рассчитан для конца закупки. Иконки гранат доступны для проверки состава закупки.')
    display_prices(mode if mode == 'Только счёт' else mode+' · эксперимент', p, labels)
    if archive and left[4] is not None and right[4] is not None:
        inputs = dict(frame_sha256=digest, equipment=[left[2], right[2]],
                      team_utility=[left[4], right[4]],
                      economy=[asdict(entry[3]) if entry[3] else None for entry in (left, right)])
        archive([a,b], p, mode, inputs)
    return True

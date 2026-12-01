"""Experimental pre-veto map view in the existing application."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from cs2_predictor.maps import MapBaseline, history_features, instant, series_probability


def pool_predictions(fixture, pool, history, as_of):
    cutoff=min(instant(fixture['start']),instant(as_of)).isoformat()
    control=MapBaseline()
    rows=[]
    for name in pool:
        target={**fixture,'map_name':name,'start':cutoff}
        f=history_features(target,history)
        p=control.predict(f)
        rows.append(dict(map_name=name,team_a=p,team_b=1-p,history_a=f['history_a'],history_b=f['history_b'],
                         map_count_a=f['map_count_a'],map_count_b=f['map_count_b'],factors=f))
    return rows


def render_maps(matches, names):
    default='reports/map_result_v1/unified/bundle.json' if Path('reports/map_result_v1/unified/bundle.json').exists() else 'reports/map_mvp_v1/final/bundle.json'
    path=Path(os.getenv('CS2_MAP_BUNDLE',default))
    if not path.exists():
        st.info('Экспериментальный map baseline ещё не подготовлен. Инструкция запуска — в README.')
        return
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get('availability_mode','strict')!='strict':
        st.warning('Research-backtest: предполагается доступность статистики после завершения серии. Историческая point-in-time доступность не подтверждена.')
    now=datetime.now(timezone.utc).isoformat()
    upcoming=[m for m in matches if m.status=='not_started' and instant(m.start)>instant(now)]
    if not upcoming:
        st.info('Предстоящих матчей нет. Обновите расписание в Settings.')
        return
    match=st.selectbox('Предстоящая серия',upcoming,format_func=lambda m:f'{names[m.team_a]} — {names[m.team_b]} | {m.start} | BO{m.best_of}')
    fixture=next((f for f in data['fixtures'] if f['id']==match.source_key),None)
    if fixture is None:
        st.info('Матч отсутствует в snapshot map baseline. Обновите экспериментальный dataset.')
        return
    st.subheader(f"{fixture['team_a_name']} — {fixture['team_b_name']}")
    st.caption(f"{fixture.get('event') or ''} · {fixture.get('tournament') or ''} · {match.start} · BO{match.best_of}")
    fitted=(path.parent/'selected_model.joblib').exists()
    report=json.loads((path.parent/'report.json').read_text(encoding='utf-8')) if fitted else {}
    st.warning(f"Экспериментальная модель {report.get('selected_model')} (выбрана по validation). Качество на новом будущем периоде не подтверждено." if fitted else 'Экспериментальный fixed rating baseline: fitted ML artifact не выбран. Production Elo доступен на странице Predictions.')
    supported=sorted({r['map_name'] for r in data['records']})
    latest=max(data['series'],key=lambda s:s['start'])
    latest_ids={s['id'] for s in data['series'] if s['event']==latest['event']}
    observed=sorted({m['map_name'] for m in data['map_catalog'] if m['series_id'] in latest_ids}&set(supported))
    pool=st.multiselect('Пул карт выбранного турнира',supported,default=observed,key='map_pool')
    st.caption(f"Начальный список — наблюдавшиеся карты {latest['event']}, {latest['start'][:10]}. Проверьте пул выбранного турнира: официальный текущий пул не подтверждён. Список можно изменить; названия поступают из dataset.")
    if not pool:return
    if fitted:
        from cs2_predictor.map_training import predict_maps
        try:
            rows=predict_maps(fixture['team_a'],fixture['team_b'],min(instant(now),instant(fixture['start'])).isoformat(),artifact_dir=path.parent,pool=pool,data=data)
        except ValueError as exc:
            st.info(str(exc));return
    else:rows=pool_predictions(fixture,pool,data['history'],now)
    st.caption('Вероятность условна: если команды сыграют эту карту. Это не вероятность её выбора в veto.')
    st.dataframe(pd.DataFrame([{'Карта':r['map_name'],fixture['team_a_name']:f"{r['team_a']:.1%}",fixture['team_b_name']:f"{r['team_b']:.1%}",
                                'История карты A/B':f"{r['map_count_a']}/{r['map_count_b']}"} for r in rows]),hide_index=True)
    with st.expander('История и факторы'):
        st.write('Показаны входные исторические признаки, не причинные вклады. Используется выбранный fitted артефакт.' if fitted else 'Fixed control: исторический рейтинг и сглаженная специализация карты.')
        st.dataframe(pd.DataFrame([{'Карта':r['map_name'],**r['factors']} for r in rows]),hide_index=True)
    st.subheader('После veto')
    banned=st.multiselect('Исключённые карты',pool,key=f'banned_{match.id}')
    order=st.multiselect('Сыгранные карты — добавьте в порядке игры',[m for m in pool if m not in banned],key=f'order_{match.id}')
    for i,name in enumerate(order):
        st.selectbox(f'{i+1}. {name}', ['Не указан',fixture['team_a_name'],fixture['team_b_name'],'Decider'],key=f'owner_{match.id}_{name}')
    st.caption('Пикер и decider сохраняются в текущем интерфейсе как аннотации. Исторических veto labels нет, поэтому они не меняют вероятность.')
    if len(order)==match.best_of and match.best_of in (1,3,5):
        by_map={r['map_name']:r['team_a'] for r in rows}
        p=series_probability([by_map[m] for m in order])
        st.metric('Условная вероятность победы в серии',f'{p:.1%}')
        st.caption('Приближённая комбинация вероятностей выбранных карт при независимости исходов. Это не отдельная обученная BO-модель.')
    else:
        st.info(f'Для расчёта серии выберите ровно {match.best_of} карт. До veto общий прогноз по произвольному набору не рассчитывается.')

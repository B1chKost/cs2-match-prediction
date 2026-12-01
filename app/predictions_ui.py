"""Presentation for Predictions; forecasting and persistence stay in core services."""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import streamlit as st

from cs2_predictor.features import FeatureState, build_features
from cs2_predictor.modeling import forecast
from cs2_predictor.service import market, save_prediction
from cs2_predictor.tiers import eligible_matches, training_ready
from cs2_predictor.db import utcnow
from cs2_predictor.comparison import compare_models
from app.odds_import import parse_quote_csv, quote_template


MODEL_LABELS = {"elo": "Elo Rating", "elo-fallback": "Elo Rating",
                "logistic": "Logistic Regression", "catboost": "CatBoost"}


def render_quote_import(match, names, prefix):
    with st.expander('Импорт коэффициентов из CSV'):
        st.caption('Скачайте шаблон для выбранного матча. Заполните коэффициенты, букмекера и фактическое время фиксации с часовым поясом. Рынок — победа серии; одна строка для выбранного match_id.')
        st.download_button('Скачать CSV-шаблон', quote_template(match.source_key, names[match.team_a], names[match.team_b], match.best_of),
                           file_name='series_odds.csv', mime='text/csv', key=f'{prefix}_template')
        with st.form(f'{prefix}_import'):
            uploaded = st.file_uploader('CSV-файл (UTF-8, до 100 KB)', type=['csv'], key=f'{prefix}_file')
            pasted = st.text_area('Вставить CSV', key=f'{prefix}_csv')
            if st.form_submit_button('Применить CSV'):
                try:
                    if uploaded is not None and pasted.strip():
                        raise ValueError('Выберите файл или вставку текста, не оба сразу')
                    quote = parse_quote_csv(uploaded.getvalue() if uploaded is not None else pasted,
                        match_id=match.source_key, team_a=names[match.team_a], team_b=names[match.team_b],
                        best_of=match.best_of, as_of=utcnow(), start=match.start)
                    for field, value in quote.items():
                        key = 'captured' if field == 'captured_at' else field
                        st.session_state[f'{prefix}_{key}'] = value
                    st.success('Коэффициенты перенесены в форму. Прогноз ещё не сохранён.')
                except ValueError as exc:
                    st.error(f'CSV не применён: {exc}')


def explanation_data(session, match):
    """Read the same eligible, already available results as forecast, without writes."""
    now = pd.Timestamp.now(tz="UTC")
    history = [m for m in eligible_matches(session, match.demo) if training_ready(m, now)]
    frame = build_features(history, [match]).iloc[0]
    state = FeatureState()
    # Absolute Elo is not a stored model feature; replay the existing Elo updater.
    # Snapshot only affects opponent-strength metadata, which is not displayed here.
    for previous in sorted(history, key=lambda m: (m.end, m.id)):
        if pd.Timestamp(previous.end) < pd.Timestamp(match.start):
            state.update(previous)
    return frame, {
        "a": {"elo": state.ratings[match.team_a], "count": len(state.history[match.team_a])},
        "b": {"elo": state.ratings[match.team_b], "count": len(state.history[match.team_b])}}


def display_value(value, kind="number"):
    if pd.isna(value):
        return "Нет данных"
    return f"{value:.1%}" if kind == "rate" else f"{value:.1f}"


def render_explanation(session, match, names, model):
    frame, teams = explanation_data(session, match)
    is_elo = model in {"elo", "elo-fallback"}
    with st.expander("Почему такой прогноз?"):
        st.caption("Только завершённые матчи S/A/B, известные сейчас и до начала выбранного матча. Показаны входные данные, а не вклад каждого показателя в вероятность.")
        st.markdown("**Используется в текущем прогнозе**")
        st.dataframe(pd.DataFrame([
            {"Показатель": "Elo до матча", names[match.team_a]: f"{teams['a']['elo']:.1f}", names[match.team_b]: f"{teams['b']['elo']:.1f}"},
            {"Показатель": "Матчей в истории", names[match.team_a]: str(teams['a']['count']), names[match.team_b]: str(teams['b']['count'])}
        ]), hide_index=True, key="prediction_history")
        st.write(f"Разница Elo (A − B): {frame.elo_diff:+.1f}")
        st.caption("Elo использует разницу рейтингов. Число матчей управляет сглаживанием и fallback; это не самостоятельный вход классификатора.")
        rows = []
        for label, key, kind in [("Win rate — последние 5", "wr5", "rate"),
                                 ("Win rate — последние 10", "wr10", "rate"),
                                 ("Win rate — последние 20", "wr20", "rate"),
                                 ("Отдых, дней", "rest", "number")]:
            row = {"Показатель": label}
            for side, team_id in [("a", match.team_a), ("b", match.team_b)]:
                row[names[team_id]] = "Нет истории" if teams[side]["count"] == 0 else display_value(frame[f"{key}_{side}"], kind)
            rows.append(row)
        if is_elo:
            st.markdown("**Дополнительные справочные показатели — не используются Elo**")
            st.caption("Win rate и отдых не являются самостоятельными признаками Elo Rating и не меняют этот прогноз.")
        else:
            st.markdown("**Признаки активной ML-модели**")
            st.caption("Win rate и отдых входят в Logistic Regression/CatBoost. Также используются BO, активность за 30 дней, H2H и сила соперников. Индивидуальные Elo показаны для контекста: вход модели — их разница.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, key="prediction_form")
        st.caption("Win rate сглажен: (победы + 1) / (матчи + 2); при короткой истории окно содержит меньше 5/10/20 матчей. «Нет истории» скрывает модельный prior 50%, чтобы не выдавать его за наблюдаемую статистику.")
        count = int(frame.history_count)
        if not is_elo and count < 20:
            st.info(f"Короткая история: итог смешан с Elo; вес ML — {min(count / 20, 1):.0%}.")
        elif model == "elo-fallback":
            st.info("У одной из команд меньше 5 результатов: сейчас применяется Elo fallback.")


def render_prediction(session, match, names):
    as_of = pd.Timestamp.now(tz="UTC")
    p, model, version, warning, run = forecast(session, match, None, as_of)
    st.subheader(f"Production: {MODEL_LABELS.get(model, model)}")
    left, right = st.columns(2)
    for column, team_id, probability in [(left, match.team_a, p), (right, match.team_b, 1-p)]:
        with column.container(border=True):
            st.metric(names[team_id], f"{probability:.1%}")
            st.caption("Вероятность победы до начала матча")
    fig, ax = plt.subplots(figsize=(8, 1.8))
    ax.barh([0, 1], [p, 1-p], color=["#3785e8", "#28a892"])
    ax.set_yticks([0, 1], labels=[names[match.team_a], names[match.team_b]])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Вероятность победы")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    if warning:
        st.warning(warning)
    render_explanation(session, match, names, model)
    with st.expander("Технические детали"):
        st.text(f"Версия модели: {version}")
        st.text(f"Идентификатор модели: {model}")
        if run:
            st.text(f"История обучения до (UTC): {run.trained_until}")
    st.subheader("Сравнение моделей")
    with st.container(border=True):
        diagnostic = compare_models(session, match, as_of)
        st.write(f"Активная production-модель: {MODEL_LABELS.get(model, model)}")
        st.caption(f"Общий момент прогноза (UTC): {diagnostic['as_of']}. Минимальная история команды: {diagnostic['history_count']} матчей.")
        st.dataframe(pd.DataFrame([{
            "Модель": MODEL_LABELS[row['model']],
            f"P({names[match.team_a]})": f"{row['probability_a']:.1%}" if row['probability_a'] is not None else "Недоступно",
            f"P({names[match.team_b]})": f"{1-row['probability_a']:.1%}" if row['probability_a'] is not None else "Недоступно",
            "Статус": row['status'], "Fallback": row['fallback'], "Версия": row['version'],
            "ML до fallback": f"{row['raw_probability']:.1%}" if row['raw_probability'] is not None else "—",
            "Диагностика": row['reason']
        } for row in diagnostic['rows']]), hide_index=True, key="model_comparison")
        st.caption("Сравнение не меняет production и не сохраняет отдельный прогноз. Переключатель моделей не добавлен: сохранение использует только production. Elo игнорирует BO, ML получает best_of. Event-level признаки не подключены.")
    st.subheader("Сравнение с букмекером")
    st.caption("Ручной ввод или CSV; автоматического обновления линии нет. Измените коэффициенты — сравнение пересчитается. Прогноз сохраняется только по кнопке ниже.")
    prefix = f"match_{match.id}"
    render_quote_import(match, names, prefix)
    odds_a = st.number_input(f"Коэффициент — {names[match.team_a]} (A)", min_value=1.0, value=2.0, key=f"{prefix}_odds_a")
    odds_b = st.number_input(f"Коэффициент — {names[match.team_b]} (B)", min_value=1.0, value=2.0, key=f"{prefix}_odds_b")
    calc = market(p, odds_a, odds_b)
    comparison = pd.DataFrame([
        {"Команда": names[team_id], "Вероятность букмекера без маржи": f"{calc[side]['no_vig']:.1%}",
         "Вероятность модели": f"{calc[side]['model']:.1%}",
         "Разница, п.п.": f"{calc[side]['difference'] * 100:+.1f}",
         "Теоретический EV": f"{calc[side]['ev']:+.1%}"}
        for side, team_id in [("a", match.team_a), ("b", match.team_b)]])
    st.dataframe(comparison, hide_index=True, key="bookmaker_comparison")
    st.caption(f"Маржа рынка (overround): {calc['overround']:.2%}. Разница = модель − рынок без маржи; EV = p × коэффициент − 1.")
    if max(abs(calc[side]["difference"]) for side in ("a", "b")) > .10:
        st.warning("Расхождение модели и рынка превышает 10 процентных пунктов. Проверьте участников, историю, время и коэффициенты. Это сигнал для проверки данных, а не рекомендация ставки.")
    with st.form("odds"):
        bookmaker = st.text_input("Букмекер", "Manual", key=f"{prefix}_bookmaker")
        captured = st.text_input("Время фиксации коэффициентов (UTC ISO 8601)", utcnow(), key=f"{prefix}_captured")
        if st.form_submit_button("Рассчитать и сохранить прогноз"):
            prediction = save_prediction(session, match, bookmaker, odds_a, odds_b, captured)
            st.success(f"Прогноз #{prediction.id} сохранён в {prediction.created_at}")
    st.caption("EV — теоретическое сравнение вероятностей. Автоматического размещения ставок нет.")

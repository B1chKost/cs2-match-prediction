from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sqlalchemy import select

from cs2_predictor.db import DataImport, Match, Team, database, utcnow
from cs2_predictor.demo import generate
from cs2_predictor.ingest import import_csv, settle, sync
from cs2_predictor.modeling import evaluate_run, forecast, latest_run, metrics, train
from cs2_predictor.service import history_frame, market, save_prediction
from cs2_predictor.tiers import TIER_POLICY, tier_summary
from app.predictions_ui import render_prediction
from app.maps_ui import render_maps

st.set_page_config(page_title="CS2 Predictor", layout="wide")
st.title("CS2 — прогнозы")
demo = st.sidebar.toggle("DEMO: синтетические данные", value=False)
if demo:
    st.warning("DEMO — синтетические матчи. Все показатели на этой странице учебные, не результаты на реальных данных.")
pages = ["Dashboard", "Матч", "Map Predictions", "Live-карта", *(["Predictions"] if demo else []), "History", "Settings"]
page = st.sidebar.radio("Страница", pages,
                        index={"workbench": 1, "live": pages.index("Live-карта")}.get(st.query_params.get("view"), 0))

if page == "Dashboard" and not demo:
    from app.match_workbench import MAP_MODEL, SERIES_MODEL, prematch_panel
    st.header("Рабочие модели серии и карты")
    report_path = Path(__file__).resolve().parents[1] / 'reports/vrs_residual_maps_20261117_v1/run/metrics.csv'
    if report_path.is_file():
        results = pd.read_csv(report_path)
        pooled = results[(results['slice'] == 'pooled') & (results['cohort'] == 'full')]
        series = pooled[(pooled.unit == 'series') & (pooled.model == 'frozen_control') & (pooled.comparison == 'residual')]
        maps = pooled[(pooled.unit == 'map') & (pooled.model == 'half_vrs_half_map_cb')]
        st.dataframe([{'Цель': scope, 'Модель': name, 'Наблюдений': row.n, 'Log loss': row.log_loss,
                       'Brier': row.brier, 'Точность': f'{row.accuracy:.1%}'}
                      for scope, name, subset in [('Серия', SERIES_MODEL, series), ('Карта', MAP_MODEL, maps)]
                      for row in subset.itertuples()], hide_index=True)
        st.caption('Историческая проверка на уже исследованной выборке. Для log loss и Brier меньшее значение лучше.')
    else:
        st.write(f"Серия · {SERIES_MODEL}. Карта · {MAP_MODEL}. Исторический отчёт недоступен.")
    if st.toggle("Открыть расчёт по актуальному расписанию", value=st.query_params.get("view") == "models"):
        try:
            prematch_panel(st.session_state.setdefault('workbench_previews', {}), dashboard=True)
        except (OSError, ValueError) as exc:
            st.error(f"Не удалось загрузить прогноз: {exc}")
    st.stop()

if page in ("Матч", "Live-карта"):
    if demo:
        st.info("Для этого экрана выключите DEMO. Модели используют реальное расписание.")
    else:
        from app.match_workbench import render_workbench
        try:
            render_workbench("Live-карта" if page == "Live-карта" else None)
        except (OSError, ValueError) as exc:
            st.error(f"Не удалось загрузить данные прогноза: {exc}")
    st.stop()


def calibration(report):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], "--", color="gray")
    for name, result in report.items():
        curve = result["calibration"]
        ax.plot(curve["predicted"], curve["observed"], "o-", label=name)
    ax.set(xlabel="Предсказанная вероятность", ylabel="Доля побед", xlim=(0,1), ylim=(0,1))
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)


def precision_recall_plot(report):
    fig, ax = plt.subplots()
    for name, result in report.items():
        curve = result["per_class"]["A"]["pr_curve"]
        if curve["recall"]:
            ax.step(curve["recall"], curve["precision"], where="post", label=f"{name}: AP={result['average_precision']:.3f}")
    if report:
        ax.axhline(next(iter(report.values()))["positive_rate"], linestyle="--", color="gray", label="Доля побед A (ориентир)")
    ax.set(xlabel="Recall (A)", ylabel="Precision (A)", xlim=(0,1), ylim=(0,1.05))
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)


try:
    with database()() as session:
        matches = list(session.scalars(select(Match).where(Match.demo == demo).order_by(Match.start)))
        names = {t.id: t.name for t in session.scalars(select(Team))}
        run = latest_run(session, demo)
        if page == "Dashboard":
            summary = tier_summary(session, demo)
            st.dataframe(pd.DataFrame([{"Tier": tier if tier != "unknown" else "Неизвестный", "Матчей": count} for tier, count in summary["counts"].items()]))
            st.write(f"Tier-1 (S/A): {summary['tier_1']} | Tier-2 (B): {summary['tier_2']}")
            st.metric("Пригодны для обучения за последние 6 месяцев (S/A/B)", summary["training_ready"])
            st.caption("Завершённые матчи с известными победителем и временем окончания. C/D и неизвестный tier сохраняются, но не участвуют в обучении и истории признаков.")
            if run and run.report.get("tier_policy") != TIER_POLICY:
                st.warning("Сохранённая оценка получена до фильтра tier. Запустите обучение заново; для прогнозов пока используется Elo.")
            st.metric("Матчей", len(matches))
            if matches:
                st.write("Период:", matches[0].start, "—", matches[-1].start)
            last = session.scalar(select(DataImport).where(DataImport.source.like("demo:%") if demo else ~DataImport.source.like("demo:%")).order_by(DataImport.id.desc()))
            st.write("Последний импорт:", last.created_at if last else "нет")
            st.write("Модель:", f"{run.model_name} / {run.id}" if run else "Elo baseline; обучение ещё не запускалось")
            if run:
                for warning in run.report["warnings"]:
                    st.warning(warning)
                st.caption("Неизменяемая историческая оценка: модель фиксирована до теста, признаки обновляются по завершённым матчам.")
                evaluation = evaluate_run(run)
                results = evaluation["test"]
                if results:
                    st.dataframe(pd.DataFrame({k:{m:v for m,v in value.items() if not isinstance(v, (dict, list))} for k,value in results.items()}).T)
                    calibration(results)
                    st.caption("Precision/Recall/F1: победа A, порог 0.5. AP — Average Precision; PR-AUC — площадь трапециями. Доля побед A — ориентир для AP. Дополнительно считаются показатели B и macro.")
                    with st.expander("Precision–Recall и показатели обеих сторон"):
                        precision_recall_plot(results)
                        st.dataframe(pd.DataFrame([{"model": name, "side": side, **{k:v for k,v in item.items() if k != "pr_curve"}} for name, result in results.items() for side,item in result["per_class"].items()]))
                st.expander("Полный отчёт, включая walk-forward").json(evaluation)
        elif page == "Map Predictions":
            render_maps(matches, names)
        elif page == "Predictions":
            upcoming = [m for m in matches if m.status == "not_started" and pd.Timestamp(m.start) > pd.Timestamp.now(tz="UTC")]
            if not upcoming:
                st.info("Предстоящих матчей нет. Загрузите данные в Settings.")
            else:
                match = st.selectbox("Матч", upcoming, format_func=lambda m: f"{names[m.team_a]} — {names[m.team_b]} | {m.start} | BO{m.best_of or '?'}")
                render_prediction(session, match, names)
        elif page == "History":
            if st.button("Обновить результаты из БД"):
                settle(session)
            frame = history_frame(session, demo)
            if frame.empty:
                st.info("Сохранённых прогнозов пока нет")
            else:
                model_filter = st.multiselect("Модели", sorted(frame.model.unique()))
                if model_filter:
                    frame = frame[frame.model.isin(model_filter)]
                status_filter = st.selectbox("Результат", ["Все", "Завершённые", "Ожидаются"])
                if status_filter != "Все":
                    frame = frame[frame.outcome.notna() if status_filter == "Завершённые" else frame.outcome.isna()]
                query = st.text_input("Фильтр по ID матча или букмекеру")
                if query:
                    frame = frame[frame.match_id.str.contains(query, case=False, regex=False) | frame.bookmaker.fillna("").str.contains(query, case=False, regex=False)]
                st.dataframe(frame)
                st.download_button("Выгрузить CSV", frame.to_csv(index=False).encode("utf-8-sig"), "predictions.csv", "text/csv")
                scored = frame.dropna(subset=["outcome"])
                if len(scored):
                    st.json(metrics(scored.outcome, scored.p_a))
                    st.caption("Метрики по сохранённым прогнозам; повторные прогнозы одного матча считаются отдельными строками.")
        else:
            months = st.number_input("Окно истории (календарные месяцы)", min_value=6, max_value=36, value=6)
            if st.button("Обновить PandaScore (история + предстоящие)", disabled=demo):
                with st.spinner("Загрузка; при rate limit возможна пауза"):
                    st.json(sync(session, months))
            if demo and st.button("Загрузить синтетический demo"):
                st.json(import_csv(session, generate(), demo=True))
            upload = st.file_uploader("Импорт CSV (описание колонок в README)", type="csv")
            source = st.text_input("Namespace CSV (постоянный для повторных импортов)", "csv")
            if upload and st.button("Импортировать CSV"):
                import tempfile
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "upload.csv"
                    path.write_bytes(upload.getvalue())
                    st.json(import_csv(session, path, demo=demo, source=source))
            if st.button("Обучить и выполнить backtest"):
                with st.spinner("Временная оценка и обучение"):
                    st.json(train(session, months, demo).report)
            st.subheader("Отчёты импорта и ошибки")
            for row in session.scalars(select(DataImport).order_by(DataImport.id.desc()).limit(30)):
                with st.expander(f"{row.created_at} | {row.source}"):
                    st.json(row.report)
except Exception as exc:
    st.error(f"Операция не выполнена: {exc}")

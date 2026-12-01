# cs2 match prediction

Streamlit-приложение для прогнозирования карт и серий CS2, анализа экономики раунда и чтения игрового HUD.

## Запуск

Из корня проекта с Python 3.12 в виртуальном окружении:

```sh
python -m pip install -e ".[test]"
python -m streamlit run app/streamlit_app.py
```

Рабочие базы, сохранённые модели и исходные скриншоты поставляются отдельно. Функции, использующие эти ресурсы, требуют локальной настройки.

## Исследования

- [Закупки команд и live-прогноз](reports/live_buy_sequence_v1/protocol.md)
- [Прогноз точного счёта серии](reports/series_scoreline_20261127_v1/report.md)
- [Объединённый эксперимент по картам](docs/unified_map_experiment.md) и [результаты](reports/map_result_v1/unified/results.md)

## Проверки

Быстрые проверки: `python -m pytest -m fast`. Полный набор: `python -m pytest`. [Правила проверки качества](docs/quality_gates.md).

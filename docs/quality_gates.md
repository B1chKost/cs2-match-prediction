# Постоянные проверки CS2 Predictor

## Уровни и команды

Из корня проекта, после установки тестовых зависимостей в выбранном интерпретаторе:

```powershell
.\.venv312\Scripts\python.exe -m pip install -c tests/constraints-ci.txt -e ".[test,demo]"
.\.venv312\Scripts\python.exe -m pytest -m fast
.\.venv312\Scripts\python.exe -m pytest -m "not slow"
.\.venv312\Scripts\python.exe -m pytest
```

В активном venv команды эквивалентны `python -m pytest ...`. Установка зависимостей использует сеть; сами тесты — нет. Extra demo нужен для полного parser suite; без него optional parser tests явно skip, а baseline/fast остаются независимы от реального покрытия .dem. CI full устанавливает оба extra.

- **Level 1 fast**: unit/property, probability/class encoding, swap/BO/cold fallback, golden, imputation, schema/order, serialization, temporal/data gate, workflow policy. Запрещены classifier.fit, сеть и рабочая БД. Preprocessing-statistics fit на synthetic data разрешён.
- **Level 2 full**: все тесты, SQLite/FK/idempotency/migrations, ingestion, сохранение прогнозов, синтетические train pipelines, Streamlit AppTest, parser/matching/QC, все 793 исторические строки из checked-in snapshot. Временные DB/artifacts; никакой PandaScore token. `not slow` исключает синтетическое model training и Streamlit integration, но сохраняет offline contracts.
- **Level 3 ML Validation**: только при затронутом ML. Фиксированные dataset/schema/seed/521 train IDs, два fit, никакого search/early stopping/calibration fit или promotion. В текущей задаче не запускался.

```powershell
# Автоматический отчёт существующих frozen моделей, БЕЗ обучения:
python -m cs2_predictor.ml_validation --output reports/new-frozen-audit

# Отдельный Level 3, только когда retrain разрешён/необходим:
python -m cs2_predictor.ml_validation --train --output reports/new-ml-validation

# Release gate: с текущими exposed holdout вернёт exit 2:
python -m cs2_predictor.ml_validation --require-publishable --output reports/new-release-check

# Явное воспроизведение известных reds; ожидается exit 1:
python -m pytest -m legacy_defect --runxfail
```

Output directory должна быть новой; перезапись результатов запрещена. Все команды реально передают ненулевой exit code при ошибках, без `|| true`. Frozen report содержит dataset/model hashes, feature versions, split dates/sizes/IDs, LL/Brier/Accuracy, calibration/ECE, swap deviations, missing counts и deltas. Ухудшения отмечаются; Accuracy не является единственным критерием. `publishable=False` — честное ограничение текущего exposed test, не маскируемое успешным structural gate.

## TDD и строгие исключения

Требования новых quality/report/policy API были написаны до реализации; наблюдались реальные import reds. Наблюдения сохранены в `reports/quality/tdd_history.json`, `red_reporting_policy.xml`. Текущие известные математические/data-дефекты воспроизведены `--runxfail`; полный список и порядок исправления: [continuous_audit_findings.md](continuous_audit_findings.md).

Для нового исправления сначала воспроизвести defect, после минимального изменения запустить fast, затронутые integration, затем full. Не убирать assertions. Строгий xfail разрешён только актуальным registry в conftest; после исправления запись удаляется. Сейчас остаются только raw immutable AUD-001/002 (три случая). XPASS и неожиданные исключения ломают CI. Это не разрешение маркировать новые ошибки как legacy.

## Golden и изоляция

`tests/fixtures/continuous/` содержит независимые версии legacy/refit, evaluation и corrected. Все бинарные объекты доверенные, с фиксированными SHA-256 и версиями библиотек в `tests/constraints-ci.txt`. Хранение fixtures — часть репозитория, не игнорируемые data/artifacts. Сам fixture test проверяет хеши. Обновления golden не автоматические и требуют проверенного объяснения смены версии. .env, tokens, рабочая SQLite и пользовательские predictions в fixtures не копировались.

Golden cases: Spirit—FURIA BO1/3/5 и swap, отсутствующий H2H, cold и короткая история, purged boundary, одновременный end/start. Property tests используют Hypothesis с deterministic profile/60 examples, отдельно сохранённые challengers — 25 generated cases. Схема допускает разный эффект длины серии, но не перекос стороны A/B.

`tests/conftest.py` запрещает реальные socket connections, задаёт CS2_DB/CS2_ARTIFACTS во временных директориях и пустой token. Изменение существующих production DB/model files по hash до/после проваливает session. Исторический suite переведён с локальной БД на версионированные fixtures. Независимо проверяются классы, порядок, imputation, train-only statistics и точность serialization.

## CI и required checks

Подготовлен `.github/workflows/quality.yml`: pull_request, push main/master, ручной запуск. Jobs: `policy`, `fast`, `regression`, условный `ml-validation`, итоговый `required` с `always()`. Изменения core ML/данных/моделей/зависимостей требуют Level 3; обычный UI не запускает retrain. Неизвестный diff трактуется консервативно. `.dem` checks находятся в full suite и не включают baseline training только из-за parser change. JUnit/JSON/Markdown отчёты загружаются даже при провале.

Проверьте классификацию локально:

```powershell
python -m cs2_predictor.ci --paths app/predictions_ui.py
python -m cs2_predictor.ci --paths cs2_predictor/features.py
```

В текущем workspace нет обнаруженного Git remote/.git; workflow подготовлен, но GitHub run и настройка сервера не заявляются выполненными. После подключения репозитория:

1. Выполнить первый workflow, проверить точное имя итогового status context `required` в UI.
2. Settings → Rules / Branch protection для main/master: require PR, require status checks, выбрать итоговый job `required` workflow `quality`; требовать актуальную ветку.
3. Запретить bypass для администраторов/force push, если это соответствует политике репозитория; ограничить право менять workflow/fixtures и golden expectations.
4. Для публикации моделей дополнительно требовать независимую ML evaluation и review; green CI на exposed данных не даёт promotion.

Механизм required status checks и возможный admin bypass описаны в [официальной документации GitHub](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches). Сам YAML без серверной branch protection не запрещает merge.

## Что не включено

Event-level обучение и массовые загрузки приостановлены. QC gate не приравнивает читабельный .dem к качественной карте; реальное независимое test-окно ещё не завершилось. Не устанавливался pre-commit hook: обязательные команды и CI уже определены, локальный hook не заменяет required status checks.

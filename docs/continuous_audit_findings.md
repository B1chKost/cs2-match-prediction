# Первоначальный аудит системы контроля качества

Последующее исправление: AUD-005 и AUD-003 переведены в обычные regression tests; AUD-004 исправлен для явно активированного future snapshot/as_of API. Raw immutable AUD-001/002 остаются тремя strict xfail до новых fitted models. Актуальная таблица, ограничения и TDD logs: [baseline_legacy_fixes.md](baseline_legacy_fixes.md). Ниже сохранён первоначальный аудит, а не переписанные задним числом результаты.

Дата: 15 ноября 2026 МСК. Основание: `spirit_furia_technical_audit.md`, исходники, фактические запуски тестов и frozen snapshots. Это отчёт о текущем состоянии; исправления ML в этой задаче запрещены пользователем.

## Граница задач

До последнего запроса уже был выполнен разрешённый `baseline_stabilization_v1`: один LR и один CatBoost fit на 521 исходном матче, без promotion. Затем пользователь остановил развитие ML и запросил контроль качества. В этой задаче **новых real-data fit/retrain нет**. Существующие Level 2 тесты обучают только синтетические fixtures во временных директориях. Production Elo `56ed9d02bd744c9d837bd22bdff705d9` и пользовательские predictions не меняются.

Предыдущий regression run закончился до внедрения системы: **85 passed**. Тогда отсутствовали fast/property markers и CI, часть исторических тестов зависела от локальных data/artifacts. Эти инфраструктурные пробелы устранены: fixtures находятся в tests, сеть запрещена, БД/артефакты тестов временные, реальные files контролируются hash.

Итог текущей задачи: fast **65 passed, 6 strict xfailed** (8.61 с); full **140 passed, 6 strict xfailed**, **0 skip** (34.31 с). Неожиданных падений нет. 252 Pandas FutureWarning оставлены видимыми. JUnit: `reports/quality/fast_final.xml`, `full_final.xml`.

Первый full выявил новую ошибку именно test harness: общий socket.connect deny блокировал Windows asyncio socketpair, из-за чего падали 7 AppTest. Отдельный тест дал red (`red_socketpair.xml`), затем минимальный guard fix разрешил только синхронную stdlib socketpair IPC в том же потоке. Внешние и произвольные localhost connections по-прежнему запрещены отдельными обязательными тестами. Assertions не ослаблены, ML-код не менялся.

## Воспроизведённые дефекты

| ID | Компонент | Фактическая проблема | Статус теста | Порядок исправления |
|---|---|---|---|---|
| AUD-001 | Неизменяемые raw legacy LR/CatBoost | Spirit—FURIA BO5: `p+p_swap−1` = −0.0861036011 / −0.0235860253. Внешний swap-average исправляет операционный inference, сами веса остаются асимметричными | Два строгих xfail; wrapper/property/golden обязаны проходить | Сохранить raw reference, оценивать wrapper и corrected отдельно |
| AUD-002 | Legacy LR preprocessing | `fillna(-999)` до imputer; missing indicators = 0, статистики scaler искажены sentinel | Строгий xfail на старый артефакт; новая схема тестируется отдельно | Только новая совместимая версия preprocessing и контролируемый retrain |
| AUD-003 | Уже существовавшая экспериментальная v2 схема | `elo_diff=-999` трактуется как missing, но swap делает `+999`; нарушается нечётность engineered features | Строгий xfail с точным входом. Это дефект экспериментальной v2, **не исправленный legacy и не новая регрессия quality-кода** | Первым отдельным TDD-исправлением определить контракт неизвестного Elo, без тихого изменения весов |
| AUD-004 | Temporal provenance / tier | Изменение текущего tournament.tier A→D меняет допустимость того же исторического матча. As-of tier/roster versions отсутствуют | Строгий xfail на временной SQLite | Версионировать eligibility/availability; старые backtest обозначать retrospective |
| AUD-005 | Ingestion winner/status | `not_started` с заполненным winner/end сохраняется; новый audit gate отвергает такую строку, importer не изменён | Строгий xfail; quality gate обязан проходить | Отдельно определить reject/quarantine policy и написать importer fix |

`pytest -m legacy_defect --runxfail` реально запущен: **6 failed, exit 1**. JUnit: `reports/quality/known_defects_red.xml`. Assertions не удалены. Обычный suite содержит адресные `xfail(strict=True, raises=AssertionError)`: неожиданные исключения не маскируются, XPASS проваливает gate и требует пересмотра. Registry в conftest запрещает произвольные новые xfail без явного обновления аудита.

## Ограничения качества, не являющиеся самостоятельными программными assertions

- BO5: всего 8 train, 7 validation, 5 test, 20 refit. Поддержки для уверенной отдельной калибровки BO5 мало.
- H2H отсутствует в 767/793 строках; в v2 исключён, raw legacy сохранён. Не нужно подменять отсутствие реальной историей.
- У предшествующего corrected LR на Spirit—FURIA BO5 P(Spirit)=**1.78285441%**, при BO3=56.15703998%. Математическая симметрия не гарантирует калибровку или устойчивость. Этот результат зафиксирован, не «подправлен»; модель не готова к публикации.
- Старые validation/test уже просмотрены. Они диагностические, не независимая финальная оценка. Зарезервирован будущий период стартов **[2026-11-16, 2026-12-16) UTC**, результаты до 17 декабря; нужны immutable pre-start snapshots и coverage report. Сейчас таких результатов нет.
- Историческая матрица исходного production train не сохранена. Frozen challenger matrix воспроизводима, но не доказывает неизменность всех исторических raw/tier на старых стартах.
- Pandas выдаёт FutureWarning о downcasting object после fillna в legacy inference на некоторых missing-входах. Предупреждения видимы, не подавлены глобально; ML-код в этой задаче не менялся.

## Сравнение сохранённых моделей (без нового обучения)

Одинаковые 129 test IDs, модели evaluation обучались на одинаковых 521 IDs. **Exposed diagnostic test**:

| Модель | Log Loss | Brier | Accuracy | ECE, 10 bins |
|---|---:|---:|---:|---:|
| Elo | 0.667068 | 0.237346 | 55.8140% | 0.079060 |
| LR исходная | 0.676050 | 0.240909 | 58.9147% | 0.102209 |
| LR + sym | 0.684765 | 0.245235 | 58.1395% | 0.084124 |
| LR corrected (предыдущий эксперимент) | 0.709856 | 0.249291 | 57.3643% | 0.094432 |
| CatBoost исходная | 0.687850 | 0.240645 | 63.5659% | 0.079304 |
| CatBoost + sym | 0.675391 | 0.239596 | 61.2403% | 0.068435 |
| CatBoost corrected (предыдущий эксперимент) | 0.659043 | 0.232868 | 60.4651% | 0.079397 |

LR ухудшился по proper scoring rules; CatBoost улучшился по Log Loss/Brier, но потерял Accuracy относительно исходного. Это явно зарегистрировано как investigation required. Ни один вариант не объявлен лучшим для production. Автоматический JSON/Markdown отчёт также включает validation, calibration bins, missing counts, versions/hashes, dates, deltas и swap deviations: `reports/quality/frozen_ml_audit/`.

## .dem и QC

Существующий парсер намеренно возвращает technical success без доказанной complete-map QC. Round-count mismatch записывается, но не означает полноценную карту. Проверены загрузка/hash/magic/size, float SteamID refusal, round attribution, parser failure, stable-ID/manual matching и availability — на фейковых файлах/HTTP и маленьких tables.

Новый `require_event_training_manifest` fail-closed требует раздельные technical/QC статусы, verified hash, совпадающие rounds/score/teams/map, десять уникальных точных SteamID, reviewed matching и доступность до прогноза. Он не выдаёт QC автоматически и не включает event training. В проекте нет активного event trainer; любой будущий builder обязан вызывать этот gate. Нулевое реальное покрытие не блокирует baseline/UI CI. Настоящий `.dem` replay на внешнем архиве не выполнялся, event features не подключены.

## Приоритеты дальнейших задач

1. AUD-003 и AUD-005: воспроизводящий red уже есть; отдельно согласовать контракт и минимальные исправления. Снять соответствующий xfail только после green полного suite.
2. AUD-004: as-of provenance, immutable prediction snapshots и версионированный tier. Не обещать строгую историческую воспроизводимость до этого.
3. Расследовать экстремальный BO5 LR и деградацию scoring; один фиксированный эксперимент с независимым будущим test, без подбора по exposed test.
4. Legacy AUD-001/002 сохранить как неизменяемый reference; не переписывать старые артефакты или golden probabilities.
5. Только после стабильного baseline возвращаться к .dem QC/coverage. Никакой автоматической смены production.

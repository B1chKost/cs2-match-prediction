# Объединённый map-level эксперимент — 2026-11-16

Итоговая директория: `reports/map_result_v1/unified/`. В ней реальные dataset,
шесть fitted LR/CatBoost artifacts, selected_model.joblib и report.json.
Предыдущие experiment/final/completed — промежуточные development snapshots,
не актуальные результаты. Никакого нового downloader/matcher/БД не создано.

## Данные и targets

Проверены все844 raw: SHA256 совпали. Действующий ingestion/full-event QC,
CAS, checkpoints, Parquet, source manifests, production Elo и predictions
не изменялись. Одна parsed-manifest ошибка остаётся в старом процессоре;
для map-result её карта читается напрямую из корректного raw.

Независимые профили реализованы чистыми функциями в cs2_predictor/map_qc.py:

| Профиль | Пригодных карт | Требования |
|---|---:|---|
| map-result | 836 | canonical teams из metadata данной карты, parent/map/date, согласованный именованный результат и unordered terminal score; разрешимый raw winner не должен противоречить |
| round-stats | 457 | разрешимые команды/победители каждого раунда, сверенный результат, последовательные раунды и основные tick intervals, экономика |
| full-event | 234 | существующий неизменённый строгий event QC |

Профили пересекаются, их количества не складываются. Full-event включает
прежние freeze/side/event checks. Map-result не требует freeze_end_tick,
полной side sequence, Parquet или полной пригодности всех событий.

557 labels подтверждены разрешённым canonical raw round score и именованным
результатом;279 — согласованными source-native winner/teamStats.won и
терминальным unordered score каталога/raw при непригодных round events.
Это консенсус внутри источника, не независимая внешняя верификация.
При разрешимом конфликте raw winner label отвергается. Ориентация score не
выводится из display order. Winner не выводится из номера карты или fuzzy name.

Все202 ticks-only карты приняты для map-result. Из373 прежних winner-related
отказов365 имеют валидный map label; причины отказа относятся к неполноте
раундов/identity/данных событий, а не обязательно к неизвестному исходу карты.
Из239 side_sequence отказов236 пригодны для target, из113 steamids —106.
12 карт дополнительно возвращены: raw результат однозначен, а Unknown loser
в teamStats не должен блокировать достоверного named/raw победителя.

Восемь исключений:2397619-m2,2397608-m1,2397603-m2,2396598-m1,
2396587-m2,2396579-m1,2394894-m2,2394228-m1 (все с префиксом hltv-).
Именованные team stats неполны/противоречивы, а raw result нельзя полностью
разрешить; у2394228-m1 отсутствует named winner. Их labels не придумывались.
Полные причины, raw counts и evidence каждой из844 карт — `qc_maps.json`;
короткая таблица8 исключений — `results.md`.

## Объединение и доступность

Переиспользован существующий простой JOIN:250 matched series,132 unmatched,
0 ambiguous,47 PandaScore team IDs связаны с HLTV canonical IDs. Остальные
map labels не отбрасываются из-за отсутствия PandaScore-связи.
История PandaScore:7405 finished matches с известным end_at. Неизвестные в
rlin соперники сохраняют собственные PandaScore IDs, а не исчезают из истории.
Никакого объединения разных команд по похожим названиям нет.

Одна строка=карта; всего836 строк,56 команд,8 названий карт:
Ancient117,Anubis68,Cache73,Dust2154,Inferno119,Mirage159,Nuke119,Overpass27.
Период:20 мая03:15 UTC —31 октября11:00 UTC2026.

Research availability: для530 карт используется окончание связанной
PandaScore-серии; для306 — raw.match_stats.created_at как консервативный
timestamp готовой статистики/верхняя граница окончания. Это не timestamp
ноябрьского download. Observed time сохраняется отдельно. При отсутствии
обоих источников предусмотрен явно помеченный fallback series_start+48h,
с допущением, что серия завершилась в этом интервале; на текущих836 строках
он не понадобился. Demo duration не выдаётся за wall-clock completion.

History содержит раздельные PandaScore series results и source maps; A
использует только PandaScore strength, B/C добавляют только прошлые карты.
Результаты одного уровня не считаются дважды в одной и той же strength history.
Связанные PandaScore результаты получают тот же parent series ID, чтобы
запретить self-leakage. Все карты target series исключены из features, даже
если подставить им ранний available_at. End/availability строго раньше cutoff.

Strict режим остаётся отдельным и стандартным без --availability-mode.
Research не объявляется строго подтверждённым point-in-time backtest.

## Признаки и покрытие

43 исходных feature/count поля, в модели явно выбраны signed contrasts.
IDs/target/final score/map index не являются входами модели.

- A:9 contrasts — PandaScore Elo из существующего FeatureState, wr5/10/20,
  count30,rest,H2H,opponent strength и число предыдущих матчей.
- B:A+5 contrasts — map WR,count,WR30/90/180. Map WR сглажен общей формой;
  нулевая история обозначена counts, а не нулевой результативностью.
- C:B+14 contrasts — round share,CT/T win rates,full-buy win rate,ADR,opening,
  player trade estimate; для каждой метрики также coverage difference.
- Map name представлен interactions с contrasts, а не числовым map ID.
  A/B/C имеют соответственно81/126/252 derived numerical inputs для8 карт.
  Такая сложность особенно нестабильна для LR, что видно на validation.

Round/CT/T/full-buy агрегаты вычислены только для457 round-stats-ready карт.
Full-buy: equipment>=20000, взято из существующей economy convention.
ADR/trade: sample-weighted mean существующих player metrics по исторической
SteamID→team принадлежности данной прошлой карты. Opening — существующая
team metric. Никаких будущих roster данных или текущих player IDs как числовых
features. Combat агрегаты доступны только на прежних full-event/QC картах.
Raw-события не денормализуются и не теряют хронологию.

Каждое сохранённое per-map aggregate имеет value/n. Исторические means
взвешены по n. Dataset содержит null для неизвестных contrasts, модель
получает нейтральный0 и coverage contrasts; StandardScaler fit только на train.
Временные окна и smoothing фиксированы, не подбирались по test.
Полные определения групп, filled counts/проценты всех входов — `report.json`
и `results.md`; сами observation counts доступны в bundle.history. Event
features заполнены значительно реже общих/map features, это ограничение C.

## Split и обучение

Сохранены ранее объявленные calendar boundaries, не оптимизировались по scores.

| Split | Карт | Серий | Период2026 UTC |
|---|---:|---:|---|
| Train cohort | 715 |333 |20 мая —15 октября11:30 |
| Actual fit |704 |328 |Только labels available до15 октября15:10 |
| Validation |59 |24 |15 октября15:10 —25 октября15:45 |
| Test |62 |25 |26 октября08:00 —31 октября11:00 |

11 последних train labels недоступны к fit cutoff и исключены из fit, а не
выданы за прошлое. Из train cohort713 строк имеют общую историю,633 — историю
карты; validation59/59 и test62/62 имеют обе. Counts с подробностями в report.

Одинаковые rows/splits для всех моделей A/B/C; missing events не меняют выборку.
Одинаковый test не используется для выбора hyperparameters или кандидата.
Исторический test уже exposed в предыдущих итерациях: он series-disjoint от
train, но НЕ новый слепой независимый период. Неизвестный будущий test из
этого замороженного архива получить нельзя; quality/promotion ещё не доказаны.

LR:C=.2,max_iter300; CatBoost:60 iterations,depth3,learning_rate.05,
seed42,threads2. Mirrored fit/inference обеспечивает P(A,B)+P(B,A)=1.
Большого HPO, нейросетей, live fit и automatic production promotion нет.

| Model | Validation Log Loss | Test Log Loss | Test Brier | Test Accuracy |
|---|---:|---:|---:|---:|
| A_catboost | 0.682783 | 0.682654 | 0.244793 | 0.6129 |
| A_logistic | 0.701490 | 0.939788 | 0.286896 | 0.5968 |
| B_catboost | 0.680494 | 0.673140 | 0.240076 | 0.5806 |
| B_logistic | 0.890907 | 1.004670 | 0.297963 | 0.5968 |
| C_catboost | 0.657065 | 0.688681 | 0.248196 | 0.4839 |
| C_logistic | 1.762891 | 2.536780 | 0.421219 | 0.4355 |
| constant_05 | 0.693147 | 0.693147 | 0.250000 | 0.4355 |
| fixed_map_rating | 0.707458 | 0.700644 | 0.252717 | 0.5484 |

Точные числа и calibration bins — report.json (округления здесь справочные).
**Выбран C CatBoost по validation**, а не B по test. Map features B немного
лучше A на этом test; события C ухудшили test относительно B, несмотря на
лучший validation. Устойчивой пользы событий не доказано. LR с interactions
переобучается. Feature importance выбранного CatBoost подчёркивает map count,
full-buy win rate,opponent strength и coverage interactions. Это ассоциации,
не причинные объяснения. Следующий разумный validation-only эксперимент:
компактная LR без interactions и shrink low-coverage event estimates;
не выбирать модель задним числом по test и не менять архитектуру.

## Одна команда и прогнозы

Получить interpreter через python-tools на существующем cs2_predictor/cli.py.

```powershell
# Быстрый воспроизводимый эксперимент на frozen inputs, без reread6GB raw:
.venv312/Scripts/python.exe -m cs2_predictor.map_training --availability-mode historical-backtest --label-qc map-result --bundle reports/map_result_v1/unified/bundle.json --output reports/map_result_v1/new_run

# Полная сборка из существующих локальных источников (без скачивания):
.venv312/Scripts/python.exe -m cs2_predictor.map_training --availability-mode historical-backtest --label-qc map-result --output reports/map_result_v1/new_from_sources

.venv312/Scripts/python.exe -m streamlit run app/streamlit_app.py
```

Каждый output должен быть новой директорией. В weights сохранены importable
module class/schema; пути selected_model.joblib и A/B/C_* сохраняются отдельно
от production. Полные модели и dataset — `reports/map_result_v1/unified/`.

```python
from cs2_predictor.map_training import predict_maps
rows = predict_maps('Vitality', 'MOUZ', '2026-11-16T18:00:00Z')
# Необязательные pool=[...] и artifact_dir=... для конкретного эксперимента.
```

API загружает fitted selected artifact, не fixed-rating под его именем.
Features вычисляются на prediction_time; запрос раньше model fit cutoff
отклоняется. Source-known cold teams/карты используют согласованные priors и
null handling. Ambiguous names не объединяются. Default pool — наблюдавшиеся
карты последнего доступного турнира на эту дату; официальный future pool не
подтверждён, caller/UI может указать его явно в пределах supported model maps.

Streamlit Map Predictions читает этот артефакт по умолчанию, показывает
experimental research warning и конкретное имя C_catboost. Pick/ban/decider
сохранены. Pick owner не меняет ML probability без исторических labels.
Серия рассчитывается только после выбора карт, при указанной независимости.
Production series Predictions/Elo и сохранённые прогнозы не меняются.

## Проверки и сохранность

Fast/full, targeted red→green и domain evidence находятся в reports/map_result_v1/.
После всех code changes Fast:235 passed,3 прежних xfail;Full:319 passed,
3 прежних xfail. Новых failures/skip нет. Pipeline готов к коротким новым
экспериментам; новая production map-модель не опубликована.
Проверены: все844 raw hashes, result/winner conflict, parentage, duplicate IDs,
future/self leakage, split по сериям, missing/fallback, сериализация/swap всех
групп, реальный selected model prediction и UI routing fitted-vs-fixed.
Production27 files,7 predictions и processing fingerprint неизменны.
Legacy `ml_validation --train` для другой series schema не запускался;
его отсутствие не объявляется прохождением production publication gate.
Новая модель остаётся publishable=false, independent future evaluation нужна.

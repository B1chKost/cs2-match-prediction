# Unified map experiment: authoritative result

Dataset 836 maps; actual fit 704 maps/328 series; validation59/24 series; test62/25 series. Panda history7405. Selected C_catboost by validation only.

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

Same test IDs for every model. Chronological and series-disjoint, but previously exposed: not a new blind independent test. No production promotion.

## Coverage

| Feature | Filled rows | Percent |
|---|---:|---:|
| adr_coverage_diff | 836/836 | 100.0% |
| adr_diff | 173/836 | 20.7% |
| ct_win_coverage_diff | 836/836 | 100.0% |
| ct_win_diff | 541/836 | 64.7% |
| elo_diff | 836/836 | 100.0% |
| fullbuy_win_coverage_diff | 836/836 | 100.0% |
| fullbuy_win_diff | 541/836 | 64.7% |
| map_count_diff | 836/836 | 100.0% |
| map_wr_diff | 836/836 | 100.0% |
| opening_coverage_diff | 836/836 | 100.0% |
| opening_diff | 173/836 | 20.7% |
| panda_count30_diff | 836/836 | 100.0% |
| panda_h2h_diff | 26/836 | 3.1% |
| panda_history_diff | 836/836 | 100.0% |
| panda_opp_strength_diff | 526/836 | 62.9% |
| panda_rest_diff | 526/836 | 62.9% |
| panda_wr10_diff | 836/836 | 100.0% |
| panda_wr20_diff | 836/836 | 100.0% |
| panda_wr5_diff | 836/836 | 100.0% |
| round_share_coverage_diff | 836/836 | 100.0% |
| round_share_diff | 541/836 | 64.7% |
| t_win_coverage_diff | 836/836 | 100.0% |
| t_win_diff | 541/836 | 64.7% |
| trade_coverage_diff | 836/836 | 100.0% |
| trade_diff | 173/836 | 20.7% |
| wr180_diff | 836/836 | 100.0% |
| wr30_diff | 836/836 | 100.0% |
| wr90_diff | 836/836 | 100.0% |

## Excluded targets

| Map | Reason | Named winner | Named positive stats | Raw resolved score |
|---|---|---|---|---|
| hltv-2397619-m2 | named_winner_conflict | G2 | ['G2'] | {'hltv:team:5995': 12, 'hltv:team:8297': 3} |
| hltv-2397608-m1 | named_winner_conflict | Legacy | ['Legacy'] | {'hltv:team:12468': 12, 'hltv:team:12474': 4} |
| hltv-2397603-m2 | named_winner_conflict | 5star | ['5star'] | {'hltv:team:13724': 13, 'hltv:team:6248': 10} |
| hltv-2396598-m1 | named_winner_conflict | The MongolZ | ['The MongolZ'] | {'hltv:team:4773': 0, 'hltv:team:6248': 0} |
| hltv-2396587-m2 | named_winner_conflict | The MongolZ | ['The MongolZ'] | {'hltv:team:4608': 9, 'hltv:team:6248': 0} |
| hltv-2396579-m1 | named_winner_conflict | Falcons | ['Falcons', 'Unknown'] | {'hltv:team:11283': 0, 'hltv:team:6665': 7} |
| hltv-2394894-m2 | named_winner_conflict | Legacy | ['Legacy'] | {'hltv:team:12376': 13, 'hltv:team:12468': 15} |
| hltv-2394228-m1 | named_winner_conflict | None | [] | {'hltv:team:11283': 11, 'hltv:team:12468': 11} |

Full reasons and evidence for all844 maps: qc_maps.json. Winner consensus is source-native; independent external map verification is not claimed. Source label grades: {'raw_rounds_and_named_result': 557, 'named_result_consensus': 279}

## Calibration bins for selected model

[{'n': 15, 'observed': 0.26666666666666666, 'predicted': 0.3502295633733633}, {'n': 29, 'observed': 0.4482758620689655, 'predicted': 0.4973236881399307}, {'n': 18, 'observed': 0.5555555555555556, 'predicted': 0.6303996424424188}]

## Validation feature importance

[{'feature': 'map_count_diff', 'value': 6.046805624489576}, {'feature': 'fullbuy_win_diff', 'value': 5.225316119964}, {'feature': 'panda_opp_strength_diff', 'value': 4.890167034528753}, {'feature': 'de_mirage:round_share_coverage_diff', 'value': 4.438585176004365}, {'feature': 'de_mirage:panda_opp_strength_diff', 'value': 4.327199932008662}, {'feature': 'opening_coverage_diff', 'value': 4.094443526544716}, {'feature': 'de_mirage:fullbuy_win_coverage_diff', 'value': 3.814124153036748}, {'feature': 'de_anubis:wr30_diff', 'value': 3.613031509162216}, {'feature': 'panda_history_diff', 'value': 3.522812688066269}, {'feature': 'wr30_diff', 'value': 3.1296669741652354}, {'feature': 'wr180_diff', 'value': 2.5634542911216207}, {'feature': 'de_nuke:map_wr_diff', 'value': 2.2130013197969527}, {'feature': 'fullbuy_win_coverage_diff', 'value': 2.1939991691267657}, {'feature': 'de_mirage:round_share_diff', 'value': 2.090309363033587}, {'feature': 'de_anubis:elo_diff', 'value': 2.073929705388622}]

## Domain checks

{'production_changed': [], 'fingerprint_changed': [], 'predictions_unchanged': True, 'unique_map_ids': True, 'series_disjoint': True, 'self_future_leakage_test': True, 'serialized_prediction_symmetric': True, 'test_exposed': True, 'publishable': False}
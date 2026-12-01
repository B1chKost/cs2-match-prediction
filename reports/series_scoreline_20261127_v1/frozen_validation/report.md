# ML regression report

Dataset: baseline-audit-2026-11-14-v1 (ef9dde8e2fd178f7af24f30eb84e64ddf65f74ffa3a81925c1cb913384e20fd4).

Classifier fitting performed: False; fit count: 0.

**Historical holdouts are exposed. Independent final evaluation pending. Publication is not approved.**

| Split | Kind | Version | n | Log Loss | Brier | Accuracy | ECE |
|---|---|---|---:|---:|---:|---:|---:|
| validation | logistic | original | 142 | 0.701135 | 0.252786 | 55.6338% | 0.091301 |
| validation | logistic | symmetrized | 142 | 0.705877 | 0.255509 | 52.1127% | 0.117650 |
| validation | logistic | corrected | 142 | 0.708604 | 0.253718 | 54.2254% | 0.101488 |
| validation | logistic | elo | 142 | 0.696962 | 0.251765 | 50.7042% | 0.066592 |
| validation | catboost | original | 142 | 0.728472 | 0.266349 | 48.5915% | 0.117420 |
| validation | catboost | symmetrized | 142 | 0.722249 | 0.262017 | 50.0000% | 0.114462 |
| validation | catboost | corrected | 142 | 0.699159 | 0.251694 | 53.5211% | 0.080175 |
| validation | catboost | elo | 142 | 0.696962 | 0.251765 | 50.7042% | 0.066592 |
| test | logistic | original | 129 | 0.676050 | 0.240909 | 58.9147% | 0.102209 |
| test | logistic | symmetrized | 129 | 0.684765 | 0.245235 | 58.1395% | 0.084124 |
| test | logistic | corrected | 129 | 0.709856 | 0.249291 | 57.3643% | 0.094432 |
| test | logistic | elo | 129 | 0.667068 | 0.237346 | 55.8140% | 0.079060 |
| test | catboost | original | 129 | 0.687850 | 0.240645 | 63.5659% | 0.079304 |
| test | catboost | symmetrized | 129 | 0.675391 | 0.239596 | 61.2403% | 0.068435 |
| test | catboost | corrected | 129 | 0.659043 | 0.232868 | 60.4651% | 0.079397 |
| test | catboost | elo | 129 | 0.667068 | 0.237346 | 55.8140% | 0.079060 |

Degradations (not automatically treated as code errors):

- validation/logistic/symmetrized: log_loss, brier, ece, accuracy vs same-model original; investigation required.
- validation/logistic/corrected: log_loss, brier, ece, accuracy vs same-model original; investigation required.
- validation/logistic/elo: accuracy vs same-model original; investigation required.
- test/logistic/symmetrized: log_loss, brier, accuracy vs same-model original; investigation required.
- test/logistic/corrected: log_loss, brier, accuracy vs same-model original; investigation required.
- test/logistic/elo: accuracy vs same-model original; investigation required.
- test/catboost/symmetrized: accuracy vs same-model original; investigation required.
- test/catboost/corrected: ece, accuracy vs same-model original; investigation required.
- test/catboost/elo: accuracy vs same-model original; investigation required.

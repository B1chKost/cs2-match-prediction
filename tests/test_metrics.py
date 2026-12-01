import json
from types import SimpleNamespace

import pandas as pd
import pytest

from cs2_predictor.modeling import evaluate_run, metrics


def test_precision_recall_f1_ap_and_pr_auc_known_example():
    result = metrics([0, 1, 1, 0], [.1, .4, .8, .7])
    assert result["precision"] == result["recall"] == result["f1"] == .5
    assert result["f1_macro"] == .5
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]
    assert result["average_precision"] == pytest.approx(5/6)
    assert result["pr_auc"] == pytest.approx(19/24)
    assert result["roc_auc"] == .75
    assert result["positive_rate"] == .5


def test_metrics_both_sides_and_side_invariant_macro():
    y, p = [0, 1, 1, 1, 0], [.1, .4, .8, .9, .7]
    a = metrics(y, p)
    b = metrics([1-v for v in y], [1-v for v in p])
    assert a["average_precision_macro"] == pytest.approx(b["average_precision_macro"])
    assert a["f1_macro"] == b["f1_macro"]
    assert a["per_class"]["B"]["precision"] == b["precision"]
    assert a["per_class"]["A"]["support"] == 3
    assert a["per_class"]["B"]["support"] == 2


@pytest.mark.parametrize("label", [0, 1])
def test_single_class_discrimination_undefined_and_json_safe(label):
    result = metrics([label, label], [.3, .7])
    assert result["average_precision"] is None
    assert result["pr_auc"] is None
    assert result["roc_auc"] is None
    assert result["warnings"]
    json.dumps(result, allow_nan=False)


def test_zero_predicted_positives_and_constant_probability_baseline():
    result = metrics([0, 1, 1, 0], [.2]*4)
    assert result["precision"] == result["recall"] == result["f1"] == 0
    assert result["average_precision"] == result["positive_rate"] == .5


@pytest.mark.parametrize("y,p", [([], []), ([1], []), ([2], [.5]), ([1], [float("nan")]), ([1], [1.1])])
def test_invalid_metric_inputs(y, p):
    with pytest.raises(ValueError):
        metrics(y, p)


def test_evaluate_frozen_predictions_does_not_modify_model_or_report(tmp_path):
    path = tmp_path / "historical_test.csv"
    pd.DataFrame({"y": [0, 1, 1, 0], "p_elo": [.1, .4, .8, .7]}).to_csv(path, index=False)
    original_bytes = path.read_bytes()
    original_report = {"demo": True, "test": {"elo": {"old": "immutable"}}}
    run = SimpleNamespace(artifact=str(tmp_path / "not-loaded.joblib"), report=original_report)
    evaluation = evaluate_run(run)
    assert evaluation["test"]["elo"]["average_precision"] == pytest.approx(5/6)
    assert original_report["test"] == {"elo": {"old": "immutable"}}
    assert path.read_bytes() == original_bytes

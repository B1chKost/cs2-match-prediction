import numpy as np
import pytest
from cs2_predictor.experiment_stats import paired_block_intervals,score_summary

pytestmark=pytest.mark.fast


def test_paired_intervals_identical_and_blocked_constant_difference():
    y=np.tile([0,1],10)
    groups=np.repeat(np.arange(10),2)
    p=np.where(y==1,.75,.25)
    same=paired_block_intervals(y,p,p,groups,repeats=100,seed=42)
    assert same['status']=='ok'
    for value in same['metrics'].values():
        assert value['point']==pytest.approx(0)
        assert value['low']==pytest.approx(0) and value['high']==pytest.approx(0)
    diff=paired_block_intervals(y,p,np.full(len(y),.5),groups,repeats=100,seed=42)
    assert diff['metrics']['log_loss']['point']==pytest.approx(np.log(.5/.75))
    assert diff['metrics']['brier']['point']==pytest.approx(.0625-.25)
    assert diff==paired_block_intervals(y,p,np.full(len(y),.5),groups,repeats=100,seed=42)


def test_small_cluster_support_is_not_false_precision():
    ci=paired_block_intervals([0,1],[.2,.8],[.5,.5],['one','one'],repeats=10,seed=42)
    assert ci['status']=='insufficient_clusters'
    assert ci['metrics']['log_loss']['low'] is None


def test_metrics_calibration_and_single_class_auc():
    score=score_summary([0,1,0,1],[.5]*4)
    assert score['log_loss']==pytest.approx(np.log(2))
    assert score['brier']==.25 and score['roc_auc']==.5
    assert sum(b['n'] for b in score['calibration'])==4
    assert score_summary([1,1],[.4,.6])['roc_auc'] is None


def test_fit_budget_no_retries_or_implicit_refit(tmp_path):
    from cs2_predictor.controlled_v3 import FitLedger
    ledger=FitLedger(tmp_path,allow_refit=False)
    ledger.claim('evaluation','logistic',521)
    with pytest.raises(FileExistsError):ledger.claim('evaluation','logistic',521)
    with pytest.raises(ValueError):ledger.claim('refit','logistic',793)
    with pytest.raises(ValueError):ledger.claim('evaluation','catboost',793)
    ledger.claim('evaluation','catboost',521)

import numpy as np
import pandas as pd
import pytest

from scripts.baseline_research_models import FitBudget
import scripts.run_vrs_residual_maps as runner
from test_vrs_strength import data


@pytest.mark.fast
def test_diagnostic_metadata_accepts_unavailable_market_tier_without_inference():
    row=data().iloc[0].copy()
    for key in ('focus_slice','focus_rank_a','focus_rank_b'):row[key]=None
    assert runner.diagnostics(row)['tier']==row.tier
    missing=row.drop('tier')
    result=runner.diagnostics(missing)
    assert result['tier'] is None and result['best_of']==row.best_of
    assert result['vrs_both'] is True


@pytest.mark.fast
def test_resume_never_refits_a_claimed_fit_and_requires_its_saved_artifact(tmp_path):
    budget=FitBudget(tmp_path/'ledger',2);seen=[];path=tmp_path/'first.joblib'
    def fit():seen.append('fit');return {'fixed':42}
    assert runner.fit_once(path,budget,'first',fit,False)=={'fixed':42}
    assert runner.fit_once(path,budget,'first',fit,True)=={'fixed':42}
    assert seen==['fit'] and len(list(budget.root.glob('*.json')))==1
    budget.claim('interrupted')
    with pytest.raises(RuntimeError,match='claimed'):
        runner.fit_once(tmp_path/'missing.joblib',budget,'interrupted',fit,True)
    assert seen==['fit']

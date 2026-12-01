from pathlib import Path
import yaml
from cs2_predictor.ci import classify_changes


def test_ui_does_not_trigger_training():
    assert classify_changes(['app/predictions_ui.py','docs/readme.md'])['ml'] is False


def test_all_ml_sensitive_changes_require_validation():
    for path in ('cs2_predictor/modeling.py','cs2_predictor/features.py','cs2_predictor/symmetric.py',
                 'cs2_predictor/artifacts.py','cs2_predictor/comparison.py','cs2_predictor/service.py',
                 'tests/fixtures/continuous/history.csv','cs2_predictor/ml_validation.py'):
        assert classify_changes([path])['ml'] is True,path


def test_dem_scope_does_not_force_baseline_training():
    result=classify_changes(['demo_ingestion/parser.py'])
    assert result['dem'] and not result['ml']


def test_workflow_required_gate_no_ignored_failures():
    workflow=yaml.safe_load((Path(__file__).parents[1]/'.github/workflows/quality.yml').read_text())
    assert {'policy','fast','regression','ml-validation','required'}<=set(workflow['jobs'])
    for job in workflow['jobs'].values():
        assert not job.get('continue-on-error',False)
        assert all(not step.get('continue-on-error',False) for step in job.get('steps',[]))
    assert workflow['jobs']['required']['if']=='always()'

import json
import pytest
from cs2_predictor.ml_validation import run,main
from cs2_predictor.symmetric import SymmetricBaselineClassifier


def test_frozen_report_never_retrains_and_blocks_publication(tmp_path,monkeypatch):
    monkeypatch.setattr(SymmetricBaselineClassifier,'fit',lambda *a,**kw:pytest.fail('Frozen report attempted classifier fit'))
    output=tmp_path/'report'
    report=run(output,train=False)
    assert report['fit_count']==0 and report['training_performed'] is False
    assert report['publishable'] is False
    assert report['metadata']['sizes']=={'train':521,'validation':142,'test':129}
    assert report['metadata']['purged_ids']==[4967]
    for parts in report['comparisons'].values():
        for part in parts.values():
            assert set(part['metrics'])=={'original','symmetrized','corrected','elo'}
    assert (output/'report.md').exists() and (output/'metrics.csv').exists()
    assert json.loads((output/'report.json').read_text())['fit_count']==0
    with pytest.raises(FileExistsError):
        run(output,train=False)


@pytest.mark.fast
def test_release_gate_has_nonzero_exit_without_independent_test(monkeypatch,tmp_path):
    monkeypatch.setattr('cs2_predictor.ml_validation.run',lambda *args:dict(publishable=False))
    monkeypatch.setattr('sys.argv',['ml_validation','--output',str(tmp_path/'out'),'--require-publishable'])
    assert main()==2

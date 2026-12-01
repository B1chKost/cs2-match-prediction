import numpy as np
import pandas as pd
import pytest
from cs2_predictor.ml_report import comparison_report


def test_ml_report_same_matches_metadata_and_calibration():
    frame=pd.DataFrame({'id':[11,12,13,14],'y':[0,1,0,1],'rest_a':[np.nan,1,2,3]})
    predictions={'original':pd.Series([.2,.8,.4,.6],index=frame.id),
                 'new':pd.Series([.3,.7,.4,.6],index=frame.id)}
    report=comparison_report(frame,predictions,{'dataset_version':'unit-v1','feature_schema':'unit','model_version':'unit'})
    assert report['n']==4
    assert report['missing_values']['rest_a']==1
    assert report['metrics']['new']['log_loss']>report['metrics']['original']['log_loss']
    assert report['delta_vs_original']['new']['log_loss']>0
    assert report['degradations']['new']
    assert len(report['metrics']['new']['calibration'])==10
    assert sum(r['n'] for r in report['metrics']['new']['calibration'])==4


def test_ml_report_rejects_different_match_ids():
    frame=pd.DataFrame({'id':[11,12],'y':[0,1]})
    with pytest.raises(ValueError,match='match IDs'):
        comparison_report(frame,{'original':pd.Series([.2,.8],index=[11,13])},{})


@pytest.mark.parametrize('p',[[np.nan,.8],[np.inf,.8],[-.1,.8],[.2,1.1]])
def test_ml_report_rejects_invalid_probabilities(p):
    frame=pd.DataFrame({'id':[11,12],'y':[0,1]})
    with pytest.raises(ValueError):
        comparison_report(frame,{'original':pd.Series(p,index=frame.id)},{})

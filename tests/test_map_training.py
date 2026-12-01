import copy

import joblib
import numpy as np
import pytest

from cs2_predictor.map_training import SymmetricMapModel, SIGNED,FEATURE_SETS,CalibratedMapElo


def test_elo_map_calibration_uses_train_only_and_preserves_swap():
    rows=[dict(features={'elo_diff':x},team_a_win=int(x>0)) for x in (-200,-100,100,200)]
    model=CalibratedMapElo().fit(rows);p=model.predict(rows)
    swapped=[dict(features={'elo_diff':-r['features']['elo_diff']}) for r in rows]
    assert np.allclose(p+model.predict(swapped),1)
    assert model.predict([dict(features={'elo_diff':0})])[0]==.5


@pytest.mark.parametrize('kind',['logistic','catboost'])
@pytest.mark.parametrize('feature_set',['legacy','A','B','C'])
def test_map_model_swap_and_serialization(tmp_path,kind,feature_set):
    rows=[dict(map_name='de_nuke' if i%2 else 'de_mirage',team_a_win=int(i%3!=0),
               features={k:(i%7-3)/10 for k in FEATURE_SETS[feature_set]}) for i in range(40)]
    model=SymmetricMapModel(kind,feature_set).fit(rows)
    swapped=copy.deepcopy(rows)
    for r in swapped:
        r['features']={k:-v for k,v in r['features'].items()}
    assert np.allclose(model.predict(rows)+model.predict(swapped),1)
    joblib.dump(model,tmp_path/'model.joblib')
    assert np.allclose(joblib.load(tmp_path/'model.joblib').predict(rows),model.predict(rows))
    wrong_schema=copy.deepcopy(rows)
    for r in wrong_schema:r['schema']='premap-v1-historical-backtest'
    with pytest.raises(ValueError,match='schema'):
        model.predict(wrong_schema)

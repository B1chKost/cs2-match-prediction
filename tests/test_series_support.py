from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from scripts.series_support_models import OnlineBoState, support_probability, replay_online

pytestmark = pytest.mark.fast


def state(swapped=False):
    frozen = SimpleNamespace(teams_=[1,2], coefficients_=np.array([.3,-.3]), C=1., cutoff_='2026-06-01T00:00Z')
    past = pd.DataFrame([dict(id=1,team_a=1,team_b=2,y=1,best_of=3,start='2026-05-01T00:00Z',end='2026-05-01T02:00Z')])
    if swapped:
        past = past.assign(team_a=2,team_b=1,y=0)
    return OnlineBoState(frozen,past), frozen, past


def result(**changes):
    row=dict(id=2,team_a=1,team_b=2,y=1,best_of=3,start='2026-06-02T00:00Z',end='2026-06-02T02:00Z')
    return {**row,**changes}


def test_support_uses_fitted_population_and_cold_component_has_zero_weight():
    assert support_probability(.9,.6,0,100)==pytest.approx(.6)
    assert support_probability(.9,.6,10,100)==pytest.approx(.75)
    assert support_probability(.1,.4,100,10)==pytest.approx(.25)
    for args in [(.9,.6,-1,10),(.9,.6,np.nan,10),(.9,np.inf,5,10),(1.1,.6,1,1)]:
        with pytest.raises(ValueError):support_probability(*args)


def test_online_updates_after_completion_are_symmetric_and_keep_frozen_weights(tmp_path):
    s,frozen,_=state();reverse,_,_=state(True)
    before=frozen.coefficients_.copy()
    first=s.predict(1,2,3,'2026-06-02T00:00Z')
    s.update(result());reverse.update(result(team_a=2,team_b=1,y=0))
    after=s.predict(1,2,3,'2026-06-03T00:00Z')
    assert after>first
    assert after==pytest.approx(reverse.predict(1,2,3,'2026-06-03T00:00Z'))
    assert after+s.predict(2,1,3,'2026-06-03T00:00Z')==pytest.approx(1)
    assert s.support(1,2)==(2,2) and s.support(1,99)==(2,0)
    np.testing.assert_array_equal(before,frozen.coefficients_)
    path=tmp_path/'state.joblib';joblib.dump(s,path)
    assert joblib.load(path).predict(1,2,3,'2026-06-03T00:00Z')==after


def test_bo_cold_temporal_duplicate_and_invalid_input_contract():
    s,_,_=state()
    probs=[s.predict(1,2,bo,'2026-06-02T00:00Z') for bo in (1,3,5)]
    assert .5<probs[0]<probs[1]<probs[2]<1
    assert s.predict(98,99,3,'2026-06-02T00:00Z')==.5
    for args in [(1,1,3,'2026-06-02T00:00Z'),(1,2,np.nan,'2026-06-02T00:00Z'),(1,2,3,'2026-05-01T00:00Z')]:
        with pytest.raises(ValueError):s.predict(*args)
    s.update(result())
    with pytest.raises(ValueError):s.update(result())
    with pytest.raises(ValueError):s.predict(1,2,3,'2026-06-02T02:00Z')
    with pytest.raises(ValueError):s.update(result(id=3,end='2026-06-01T23:00Z'))
    with pytest.raises(ValueError):s.update(result(id=3,y=np.nan))


def test_frozen_initialization_rejects_future_training_and_wrong_vocabulary():
    _,frozen,past=state()
    with pytest.raises(ValueError):OnlineBoState(frozen,past.assign(end='2026-06-01T00:00Z'))
    with pytest.raises(ValueError):OnlineBoState(frozen,past.assign(team_b=99))


def test_replay_equal_time_result_and_future_labels_cannot_change_earlier_forecast():
    _,frozen,past=state()
    targets=[dict(key='first',as_of='2026-06-02T02:00Z',team_a=1,team_b=2,best_of=3),
             dict(key='next',as_of='2026-06-03T00:00Z',team_a=1,team_b=2,best_of=3)]
    future=result(id=3,start='2027-01-01T00:00Z',end='2027-01-01T02:00Z')
    _,a=replay_online(frozen,past,[result(),future],targets)
    _,b=replay_online(frozen,past,[result(y=0),{**future,'y':0}],targets)
    _,c=replay_online(frozen,past,[result(),{**future,'y':np.nan}],targets)
    assert a['first']==b['first'] and a['next']['raw']>b['next']['raw']
    assert a==c and a['first']['support']==(1,1) and a['next']['support']==(2,2)

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from scripts.vrs_prospective import build_prediction, select_quote, settlement
from cs2_predictor.prospective import ImmutableJournal, write_prediction_once
from scripts.dual_study import study_window

pytestmark=pytest.mark.fast
WINDOW=study_window('2026-11-17T12:00Z')


class Scale:
    cutoff_='2026-09-12T00:00Z'
    def predict(self,frame,fallback):
        d=(frame.vrs_points_a-frame.vrs_points_b).to_numpy()
        return np.where(np.isfinite(d),np.where(d>0,.8,np.where(d<0,.2,.5)),fallback)


def baseline():
    return dict(as_of='2026-11-19T11:30:00Z',prediction_completed_at='2026-11-19T11:30:01Z',
        source={'available_at':'2026-11-19T11:29Z','path':'source.json'},study_id='old-study',
        target=dict(source_key='pandascore:10',start='2026-11-19T12:00Z',status='not_started',winner=None,end=None,team_a=1,team_b=2,best_of=3),
        probabilities={'series':dict(a=.6,b=.4,model_version='old',created_at='2026-11-17T12:00Z')})


def snapshots(captured='2026-11-17T18:00Z'):
    return [dict(nominal_date='2026-11-02T00:00Z',assumed_available_at='2026-11-04T00:00Z',captured_at=captured,
        teams={'A':dict(points=1800,rank=5),'B':dict(points=1400,rank=40)})]


def build(b=None,at='2026-11-19T11:30:02Z',snaps=None):
    return build_prediction(b or baseline(),clock=lambda:pd.Timestamp(at),model=Scale(),snapshots=snaps if snaps is not None else snapshots(),
        canonical_team=lambda team:{1:'A',2:'B'}.get(team,str(team)),window=WINDOW,candidate_id='vrs-candidate',
        frozen_at='2026-11-17T19:00Z',source_path='baseline.json')


def test_frozen_sidecar_produces_real_future_forecast_and_preserves_reference(tmp_path):
    p=build()
    assert p['probabilities']['series']['a']==pytest.approx(.7)
    assert p['information_cutoff']==baseline()['as_of']
    assert pd.Timestamp(p['as_of'])>pd.Timestamp(p['information_cutoff'])
    assert p['baseline_reference']['p']==.6 and p['market']['p'] is None
    journal=ImmutableJournal(tmp_path/'new')
    assert write_prediction_once(journal,'one',lambda:p)[1] is True
    assert write_prediction_once(journal,'one',lambda: (_ for _ in ()).throw(AssertionError()))[1] is False
    reverse=baseline();reverse['target'].update(team_a=2,team_b=1);reverse['probabilities']['series'].update(a=.4,b=.6)
    assert build(reverse)['probabilities']['series']['a']==pytest.approx(.3)


@pytest.mark.parametrize('at',['2026-11-19T11:35Z','2026-11-19T12:00Z','2026-11-20T11:30Z'])
def test_delayed_sidecar_cannot_backfill_primary_forecast(at):
    with pytest.raises(ValueError):build(at=at)


def test_future_vrs_capture_does_not_backfill_even_with_old_nominal_date():
    assert build(snaps=snapshots('2026-11-19T11:30:00Z'))['probabilities']['series']['a']==.6
    assert build(snaps=snapshots('2026-11-19T11:30:01Z'))['probabilities']['series']['a']==.6
    b=baseline();b['target']['winner']=1
    with pytest.raises(ValueError):build(b)


def test_latest_observed_revision_of_same_nominal_snapshot_is_used():
    old=snapshots()[0];new=deepcopy(old);new['captured_at']='2026-11-19T11:20Z'
    new['teams']['A']['points']=1000
    assert build(snaps=[old,new])['probabilities']['series']['a']==pytest.approx(.4)


def quote(**changes):
    return dict(match_id='pandascore:10',team_a=1,team_b=2,best_of=3,market='series_winner',
        odds_a=1.8,odds_b=2.2,bookmaker='Manual',captured_at='2026-11-19T11:28Z',received_at='2026-11-19T11:29Z',**changes)


def test_quotes_require_real_receipt_and_exact_cutoff_and_remove_margin_once():
    t=baseline()['target'];q=quote()
    selected=select_quote([q],t,baseline()['as_of'])
    assert selected['p']==pytest.approx(.55) and selected['bookmaker']=='Manual'
    reverse={**q,'team_a':2,'team_b':1,'odds_a':2.2,'odds_b':1.8}
    assert select_quote([reverse],t,baseline()['as_of'])['p']==pytest.approx(.55)
    for invalid in [dict(received_at='2026-11-19T11:31Z'),dict(captured_at='2026-11-19T11:31Z'),dict(captured_at='2026-11-19T11:00Z'),dict(best_of=1),dict(team_b=3)]:
        assert select_quote([{**q,**invalid}],t,baseline()['as_of']) is None
    assert select_quote([],t,baseline()['as_of']) is None
    with pytest.raises(ValueError):select_quote([{**q,'odds_a':np.inf}],t,baseline()['as_of'])
    with pytest.raises(ValueError):select_quote([q,{**q,'odds_a':1.9}],t,baseline()['as_of'])


def test_settlement_checks_actual_start_pair_and_format_without_discarding_record():
    p=build();result=dict(source_key='pandascore:10',start='2026-11-19T12:00Z',end='2026-11-19T14:00Z',status='finished',team_a=2,team_b=1,winner=1,best_of=3)
    s=settlement(p,result,'2026-11-19T14:01Z',WINDOW)
    assert s['eligible_primary'] and s['y']==1
    for change in [dict(team_b=3),dict(best_of=1),dict(start='2026-11-20T12:00Z')]:
        assert not settlement(p,{**result,**change},'2026-11-20T14:01Z',WINDOW)['eligible_primary']

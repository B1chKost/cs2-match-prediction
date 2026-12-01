"""Addressed exceptions only; strict XPASS forces review/removal on a fix.

Run --runxfail to observe the actual red assertions. No production data writes.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select
from cs2_predictor.db import Match,Tournament,database
from cs2_predictor.ingest import import_rows
from cs2_predictor.symmetric import RAW_COLUMNS,SymmetricFeatures,probability_one,swap_frame
from cs2_predictor.tiers import eligible_matches

pytestmark=[pytest.mark.fast,pytest.mark.legacy_defect]
FIX=Path(__file__).parent/'fixtures/continuous'


def spirit():
    return pd.DataFrame(json.loads((FIX/'spirit_furia_frame.json').read_text(encoding='utf-8-sig')))


@pytest.mark.parametrize('kind',['logistic','catboost'])
@pytest.mark.xfail(strict=True,reason='AUD-001: raw immutable legacy estimator is asymmetric; external wrapper only fixes operational inference',raises=AssertionError)
def test_raw_legacy_swap(kind):
    model=joblib.load(FIX/f'refit/{kind}.joblib')['model']
    frame=spirit()[RAW_COLUMNS]
    p=probability_one(model,frame.fillna(-999))
    q=probability_one(model,swap_frame(frame).fillna(-999))
    np.testing.assert_allclose(p+q,1,rtol=0,atol=1e-12)


@pytest.mark.xfail(strict=True,reason='AUD-002: legacy fillna(-999) prevented missing indicators from being fitted',raises=AssertionError)
def test_legacy_missing_indicators():
    model=joblib.load(FIX/'refit/logistic.joblib')['model']
    assert len(model.steps[0][1].indicator_.features_)>0


def test_v2_sentinel_elo_swap():
    frame=spirit().assign(elo_diff=-999)
    prep=SymmetricFeatures().fit(spirit())
    np.testing.assert_allclose(prep.transform(swap_frame(frame)),-prep.transform(frame),rtol=0,atol=1e-12)


def fixture_row():
    return dict(id='1',team_a_id='a',team_b_id='b',tournament_id='cup',tournament_tier='A',
                start='2026-01-01T10:00:00Z',end='2026-01-01T12:00:00Z',status='finished',winner_id='a',best_of=3)


def test_historical_tier_is_not_rewritten_by_later_metadata(tmp_path,monkeypatch):
    from cs2_predictor.tier_history import install_tier_history
    from cs2_predictor.tiers import upsert_tournament
    with database(tmp_path/'tiers.db')() as s:
        install_tier_history(s.get_bind())
        monkeypatch.setattr('cs2_predictor.tier_history.utcnow',lambda:'2026-01-02T00:00:00+00:00')
        import_rows(s,[fixture_row()])
        cutoff='2026-01-02T12:00:00Z'
        before={m.id for m in eligible_matches(s,as_of=cutoff)}
        assert len(before)==1
        monkeypatch.setattr('cs2_predictor.tier_history.utcnow',lambda:'2026-01-03T00:00:00+00:00')
        upsert_tournament(s,dict(id='cup',tier='D',tier_present=True),'csv')
        s.commit()
        assert {m.id for m in eligible_matches(s,as_of=cutoff)}==before


def test_upcoming_match_does_not_retain_result(tmp_path):
    with database(tmp_path/'status.db')() as s:
        report=import_rows(s,[{**fixture_row(),'status':'not_started'}])
        m=s.scalar(select(Match))
        assert report['discarded']==1 or (m.winner is None and m.end is None)

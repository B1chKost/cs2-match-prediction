import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from cs2_predictor.features import build_features,baseline
from cs2_predictor.modeling import predict_frame
from cs2_predictor.symmetric import RAW_COLUMNS,probability_one,swap_frame

FIX=Path(__file__).parent/'fixtures/continuous'
GOLD=json.loads((FIX/'golden.json').read_text())


@pytest.fixture(scope='module')
def golden_models():
    return {(stage,kind):joblib.load(FIX/stage/f'{kind}.joblib')['model']
            for stage in ('refit','corrected') for kind in ('logistic','catboost')}


def spirit_frame():
    return pd.DataFrame(json.loads((FIX/'spirit_furia_frame.json').read_text(encoding='utf-8-sig')))


@pytest.mark.parametrize('case',[r for r in GOLD['cases'] if 'legacy_lr' in r],ids=lambda c:c['id'])
def test_versioned_spirit_furia_golden(case,golden_models):
    frame=spirit_frame().assign(best_of=case['best_of'])
    if case['swapped']:
        frame=swap_frame(frame)
    assert frame.h2h_a.isna().all() and frame.h2h_b.isna().all()
    for kind,short in (('logistic','lr'),('catboost','cb')):
        legacy=golden_models['refit',kind]
        original=probability_one(legacy,frame[RAW_COLUMNS].fillna(-999))[0]
        assert original==pytest.approx(case[f'legacy_{short}'],abs=1e-10)
        assert predict_frame(legacy,frame,RAW_COLUMNS)[0]==pytest.approx(case[f'sym_{short}'],abs=1e-10)
        assert predict_frame(golden_models['corrected',kind],frame,RAW_COLUMNS)[0]==pytest.approx(case[f'corrected_{short}'],abs=1e-10)


@pytest.mark.parametrize('case',[r for r in GOLD['cases'] if r.get('kind') in ('cold','short')],ids=lambda c:c['id'])
def test_golden_cold_history_fallback(case,golden_models):
    frame=spirit_frame().assign(elo_diff=case.get('elo_diff',0),history_count=case.get('history_count',0))
    for model in golden_models.values():
        assert predict_frame(model,frame,RAW_COLUMNS)[0]==pytest.approx(case['expected_operational'],abs=1e-12)
        np.testing.assert_allclose(predict_frame(model,frame,RAW_COLUMNS)+predict_frame(model,swap_frame(frame),RAW_COLUMNS),1,atol=1e-12)


def test_golden_simultaneous_end_and_boundary():
    matches=[SimpleNamespace(**r) for r in json.loads((FIX/'temporal_matches.json').read_text())]
    frame=build_features(matches).set_index('id')
    expected=next(r for r in GOLD['cases'] if r['id']=='simultaneous_end')
    for col in ('elo_diff','history_count','wr5_a'):
        assert frame.loc[3,col]==pytest.approx(expected[f'expected_{col}'])
    boundary=pd.Timestamp('2026-01-03T12:00:00Z')
    train=frame[(pd.to_datetime(frame.start,utc=True)<boundary)&(pd.to_datetime(frame.end,utc=True)<boundary)]
    assert list(train.index)==[2]


def test_frozen_fixture_checksums():
    manifest=json.loads((FIX/'sha256.json').read_text())
    for name,digest in manifest.items():
        assert hashlib.sha256((FIX/name).read_bytes()).hexdigest()==digest,name

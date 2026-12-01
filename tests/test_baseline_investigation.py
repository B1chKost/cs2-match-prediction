"""Numerical contracts for diagnostics, with no training or production data."""
from types import SimpleNamespace
import csv
import json
import random

import numpy as np
import pandas as pd
import pytest

from scripts.investigate_baseline import loss_rows, loss_by_group, linear_contributions

pytestmark = pytest.mark.fast


@pytest.mark.parametrize('bom', [b'', b'\xef\xbb\xbf'])
def test_historical_json_report_with_optional_utf8_bom(tmp_path, bom):
    from scripts.investigate_baseline import read_json
    report = tmp_path/'report.json'
    report.write_bytes(bom + '{"demo": true, "source": "отчёт"}'.encode('utf-8'))
    assert read_json(report) == {'demo': True, 'source': 'отчёт'}


def test_demo_oracle_replay_uses_real_ids_and_mixed_iso_dates(tmp_path, monkeypatch):
    import scripts.investigate_baseline as diagnostic
    monkeypatch.setattr(diagnostic, 'ROOT', tmp_path)
    (tmp_path/'examples').mkdir()
    (tmp_path/'data').mkdir()
    rng, rows = random.Random(42), []
    dates = ['2026-05-12T00:00:00Z', '2026-09-12T20:00:00.123456Z', '2026-10-12T20:00:00Z']
    for i, date in enumerate(dates):
        a, b = rng.sample(range(8), 2)
        winner = a if rng.random() < 1/(1+10**((b-a)/8)) else b
        rows.append(dict(id=f'demo-{i}', team_a_id=f'demo-team-{a}', team_b_id=f'demo-team-{b}',
                         winner_id=f'demo-team-{winner}', best_of=[1,3,5][i], status='finished',
                         start=date, end=(pd.Timestamp(date)+pd.Timedelta(hours=2)).isoformat()))
    with (tmp_path/'examples/demo.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(demo=True, selected='elo', window_start='2026-05-12T00:00Z', validation_start='2026-09-12T19:00Z',
                  test_start='2026-10-12T19:00Z', cutoff='2026-11-12T19:00Z', sizes=dict(train=1, validation=1, test=1),
                  validation=dict(elo=dict(log_loss=np.log(2))), test=dict(elo=dict(log_loss=np.log(2))))
    (tmp_path/'data/demo-training-report.json').write_text(json.dumps(report), encoding='utf-8-sig')
    result = diagnostic.demo_diagnostics()
    assert result['generator_verified'] is True
    assert [part['n'] for part in result['splits'].values()] == [1, 1, 1]
    assert result['splits']['train']['elo'] == pytest.approx(np.log(2))
    rows[0]['winner_id'] = 'invalid-team'
    with (tmp_path/'examples/demo.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match='differs'):
        diagnostic.demo_diagnostics()


def test_logloss_diagnostic_matches_hand_calculation_and_side_swap():
    y, p = np.array([1, 0, 1]), np.array([.8, .6, 1.])
    expected = -np.log([.8, .4, .999])
    np.testing.assert_allclose(loss_rows(y, p), expected)
    np.testing.assert_allclose(loss_rows(1-y, 1-p), expected)
    with pytest.raises(ValueError):
        loss_rows([1], [np.nan])
    with pytest.raises(ValueError):
        loss_rows([2], [.5])
    with pytest.raises(ValueError):
        loss_rows([1, 0], [.5])


def test_group_loss_contributions_sum_to_overall_delta_despite_unequal_support():
    y, candidate = [1, 0, 1], [.8, .4, .2]
    groups = loss_by_group(y, candidate, [.5, .5, .5], [3, 3, 5])
    assert groups.n.tolist() == [2, 1]
    assert groups.delta_total_contribution.sum() == pytest.approx(
        np.mean(-np.log([.8, .6, .2])) - np.log(2))
    assert groups.iloc[1].delta_total_contribution == pytest.approx(np.log(.5/.2)/3)
    with pytest.raises(ValueError):
        loss_by_group(y, candidate, [.5]*3, [3])


def test_logit_contributions_use_frozen_scale_and_reconstruct_estimator():
    class FrozenTransform:
        def transform(self, frame):
            return pd.DataFrame({'elo_diff': frame.elo_diff, 'elo_diff__bo5': frame.elo_diff * (frame.best_of == 5)}, index=frame.index)

    model = SimpleNamespace(features_=FrozenTransform(),
                            scaler_=SimpleNamespace(scale_=np.array([100., 10.])),
                            estimator_=SimpleNamespace(coef_=np.array([[.2, -.5]]), intercept_=np.array([0.])))
    frame = pd.DataFrame({'elo_diff': [100., -50.], 'best_of': [3, 5]}, index=[7, 9])
    parts = linear_contributions(model, frame)
    assert parts.index.tolist() == [7, 9]
    np.testing.assert_allclose(parts.sum(axis=1), [.2, 2.4])
    assert model.scaler_.scale_.tolist() == [100., 10.]

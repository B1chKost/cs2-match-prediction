from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
import pytest

from cs2_predictor.symmetric import RAW_COLUMNS
from scripts.native_baseline_models import EXTRA, swap_rich
from scripts.map_native_models import swap_maps
from scripts.player_strength_data import KINDS, SCHEMA, PlayerHistory
from scripts.player_strength_models import player_matrix, PlayerCatBoost, PlayerMapCatBoost
from test_bo_offset import sample
from test_player_strength import admitted, target


def frame():
    f = sample()
    values = PlayerHistory([admitted()], historical=True).features(target())
    for k, v in values.items():
        f[k] = v
    return f.assign(player_schema=SCHEMA)


@pytest.mark.fast
def test_player_groups_are_explicit_missing_and_order_stable():
    f = frame()
    x = player_matrix(f, 'roster')
    assert not any('rating' in k or 'swing_mean' in k for k in x)
    assert 'player_swing_covered_a' in x
    y = player_matrix(f, 'rating')
    assert 'player_rating_mean_a' in y and 'player_swing_mean_a' not in y
    z = player_matrix(f, 'swing')
    assert 'player_swing_mean_a' in z and np.isnan(z.player_swing_mean_b.iloc[0])
    pd.testing.assert_frame_equal(z, player_matrix(f[f.columns[::-1]], 'swing'))
    with pytest.raises(ValueError, match='schema'):
        player_matrix(f.assign(player_schema='other'), 'roster')
    with pytest.raises(ValueError, match='Infinite'):
        player_matrix(f.assign(player_rating_mean_a=np.inf), 'swing')
    with pytest.raises(ValueError):
        player_matrix(f, 'guess')


@pytest.mark.integration
@pytest.mark.parametrize('kind', ['roster', 'rating', 'swing'])
def test_player_series_schema_swap_cold_reload_and_train_boundary(kind, tmp_path):
    f = frame()
    model = PlayerCatBoost(kind).fit(f, '2026-02-01T00:00Z')
    assert model.target_unit_ == 'series' and model.fit_rows_ == len(f)
    for bo in (1, 3, 5):
        probe = f.assign(best_of=bo)
        np.testing.assert_allclose(model.predict(probe)+model.predict(swap_rich(probe)), 1, atol=1e-12)
    path = tmp_path/'player.joblib'; joblib.dump(model, path)
    np.testing.assert_array_equal(model.predict(f), joblib.load(path).predict(f))
    np.testing.assert_array_equal(model.predict(f), model.predict(f[f.columns[::-1]]))
    cold = f.copy(); cold[RAW_COLUMNS] = np.nan; cold['history_count'] = 0
    for k in EXTRA:
        cold[k+'_a'] = cold[k+'_b'] = 0.
    for k in KINDS:
        cold[k+'_a'] = cold[k+'_b'] = np.nan
    np.testing.assert_allclose(model.predict(cold), .5, atol=1e-12)
    with pytest.raises(ValueError):
        PlayerCatBoost(kind).fit(f.assign(end='2026-02-01T00:00Z'), '2026-02-01T00:00Z')


@pytest.mark.integration
def test_player_map_target_stays_separate_and_serializes(tmp_path):
    values = PlayerHistory([admitted()], historical=True).features(target(map_name='de_mirage'))
    rows = [dict(id=str(i), series_id=str(i), schema='premap-early-source-adr-v1',
        qc_passed=True, team_a='A', team_b='B', map_name='de_mirage', team_a_win=i%2,
        start='2026-01-01T00:00Z', ended_at='2026-01-01T02:00Z', available_at='2026-01-01T02:00Z',
        features={**values, 'player_schema':SCHEMA, 'elo_diff':0.}) for i in range(20)]
    model = PlayerMapCatBoost().fit(rows, '2026-01-02T00:00Z')
    assert model.target_unit_ == 'map'
    np.testing.assert_allclose(model.predict(rows)+model.predict(swap_maps(rows)), 1, atol=1e-12)
    path = tmp_path/'maps.joblib'; joblib.dump(model, path)
    np.testing.assert_array_equal(model.predict(rows), joblib.load(path).predict(rows))
    bad = deepcopy(rows); bad[0]['features']['player_schema'] = 'bad'
    with pytest.raises(ValueError):
        model.predict(bad)

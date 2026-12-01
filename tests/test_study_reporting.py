import numpy as np
import pandas as pd
import pytest

from scripts.study_reporting import comparison_blocks


@pytest.mark.fast
def test_shared_market_forecast_timestamp_does_not_collapse_match_date_clusters():
    frame=pd.DataFrame(dict(unit=['series']*3,cohort=['market']*3,id=['1','2','3'],
                            start=['2026-08-01T10:00Z']*3))
    starts={1:'2026-08-02T10:00Z',2:'2026-08-03T10:00Z',3:'2026-08-03T12:00Z'}
    np.testing.assert_array_equal(comparison_blocks(frame,starts),['2026-08-02','2026-08-03','2026-08-03'])
    with pytest.raises(ValueError):comparison_blocks(frame,{1:starts[1]})


@pytest.mark.fast
def test_map_uncertainty_clusters_parent_series_and_full_series_uses_actual_start():
    maps=pd.DataFrame(dict(unit=['map']*2,cohort=['full']*2,id=['m1','m2'],
        series_id=['same','same'],start=['2026-08-02T10:00Z','2026-08-02T12:00Z']))
    np.testing.assert_array_equal(comparison_blocks(maps,{}),['same','same'])
    series=maps.assign(unit='series')
    np.testing.assert_array_equal(comparison_blocks(series,{}),['2026-08-02','2026-08-02'])

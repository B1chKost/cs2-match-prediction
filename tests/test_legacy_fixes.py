import copy
import pytest
from sqlalchemy import select
from cs2_predictor.db import Match,RawMatch,database
from cs2_predictor.ingest import normalize,import_rows

pytestmark=pytest.mark.fast


@pytest.mark.parametrize('source',['csv','pandascore'])
@pytest.mark.parametrize('field',['winner','end','both'])
def test_not_started_conflicting_result_is_quarantined(source,field,tmp_path):
    row=dict(id=1,team_a_id='a',team_b_id='b',start='2026-01-01T10:00Z',
             end='2026-01-01T12:00Z' if field in ('end','both') else None,
             winner_id='a' if field in ('winner','both') else None,status='not_started',best_of=3)
    if source=='pandascore':
        row=dict(id=1,opponents=[dict(type='Team',opponent=dict(id=x,name=x)) for x in ('a','b')],
                 scheduled_at=row['start'],end_at=row['end'],winner={'id':row['winner_id']},status='not_started',number_of_games=3)
    before=copy.deepcopy(row)
    with database(tmp_path/'quarantine.db')() as s:
        report=import_rows(s,[row],source)
        assert report['discarded']==1
        assert s.scalar(select(Match)) is None
        assert s.scalar(select(RawMatch)).payload==before
    assert row==before


def test_valid_not_started_and_finished_normalization_unchanged():
    row=dict(id=1,status='not_started',winner_id=None,end=None)
    assert normalize(row,'csv')==row
    completed={**row,'status':'finished','winner_id':'a','end':'2026-01-01T12:00Z'}
    assert normalize(completed,'csv')==completed


def test_quarantine_cannot_overwrite_existing_result(tmp_path):
    row=dict(id=1,team_a_id='a',team_b_id='b',start='2026-01-01T10:00:00Z',
             end='2026-01-01T12:00:00Z',status='finished',winner_id='a',best_of=3)
    with database(tmp_path/'existing.db')() as s:
        import_rows(s,[row])
        m=s.scalar(select(Match))
        before=(m.status,m.winner,m.end,m.updated_at)
        report=import_rows(s,[{**row,'status':'not_started'}])
        assert report['discarded']==1
        assert (m.status,m.winner,m.end,m.updated_at)==before
        assert len(list(s.scalars(select(RawMatch))))==2


def test_v2_sentinel_swap_canonicalization_and_entire_history():
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from cs2_predictor.symmetric import SymmetricFeatures,swap_frame
    frame=pd.read_csv(Path(__file__).parent/'fixtures/continuous/history.csv',float_precision='round_trip')
    prep=SymmetricFeatures().fit(frame.iloc[:521])
    for bo in (1,3,5):
        sample=frame.assign(best_of=bo,elo_diff=-999.)
        swapped=swap_frame(sample)
        assert swapped.elo_diff.isna().all()
        np.testing.assert_allclose(prep.transform(swapped),-prep.transform(sample),atol=1e-12)
        canonical=sample.assign(elo_diff=np.nan)
        pd.testing.assert_frame_equal(swap_frame(swapped),canonical)
    with pytest.raises(ValueError,match='Ambiguous'):
        prep.transform(frame.assign(elo_diff=999.))


def test_production_inspector_is_read_only_on_corrupt_fixture(tmp_path):
    from cs2_predictor.readonly_audit import inspect_upcoming
    path=tmp_path/'audit.db'
    with database(path)() as s:
        import_rows(s,[dict(id=1,team_a_id='a',team_b_id='b',start='2026-01-01T10:00:00Z',
                      end='2026-01-01T12:00:00Z',status='finished',winner_id='a',best_of=3)])
        s.scalar(select(Match)).status='not_started'  # Deliberately simulate a legacy corrupt row.
        s.commit()
    report=inspect_upcoming(path)
    assert report['affected_count']==1
    assert report['file_unchanged'] is True
    assert report['records'][0]['winner'] is not None
    assert report['records'][0]['end'] is not None
    assert report['read_only'] and report['query_only']


@pytest.mark.parametrize('kind',['logistic','catboost'])
@pytest.mark.parametrize('bo',[1,3,5])
def test_v2_missing_elo_swap_preserves_probability_and_cold_fallback(kind,bo):
    import joblib
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from cs2_predictor.modeling import predict_frame
    from cs2_predictor.symmetric import RAW_COLUMNS,swap_frame
    root=Path(__file__).parent/'fixtures/continuous'
    model=joblib.load(root/f'corrected/{kind}.joblib')['model']
    history=pd.read_csv(root/'history.csv').assign(best_of=bo,elo_diff=-999.)
    for count in (0,4,5,19,20):
        frame=history.assign(history_count=count)
        p=predict_frame(model,frame,RAW_COLUMNS)
        q=predict_frame(model,swap_frame(frame),RAW_COLUMNS)
        assert np.isfinite(p).all() and np.isfinite(q).all()
        np.testing.assert_allclose(p+q,1,atol=1e-12,rtol=0)
        if count<5:
            np.testing.assert_allclose(p,.5,atol=1e-12)

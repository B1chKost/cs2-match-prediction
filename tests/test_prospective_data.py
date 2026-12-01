import hashlib
import pandas as pd
import pytest
from sqlalchemy import select
from cs2_predictor.db import database,Match
from cs2_predictor.ingest import import_rows
from cs2_predictor.prospective_data import capture_current,frame_at

pytestmark=pytest.mark.fast


def test_capture_is_readonly_and_past_results_cannot_change_frozen_prediction(tmp_path):
    path=tmp_path/'source.db'
    common=dict(team_a_id='a',team_b_id='b',tournament_id='cup',tournament_tier='A',best_of=3)
    with database(path)() as s:
        import_rows(s,[dict(common,id=1,start='2026-01-01T10:00:00Z',end='2026-01-01T12:00:00Z',status='finished',winner_id='a'),
                       dict(common,id=2,start='2027-01-01T10:00:00Z',end=None,status='not_started',winner_id=None)])
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    snapshot=capture_current(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    target=next(m for m in snapshot['matches'] if m['status']=='not_started')
    at=pd.Timestamp(snapshot['available_at'])+pd.Timedelta(seconds=1)
    before=frame_at(snapshot,target,at)
    assert before.history_count.iloc[0]==1
    assert before.y.iloc[0] is None
    with pytest.raises(ValueError,match='available'):
        frame_at(snapshot,target,snapshot['available_at'])
    with database(path)() as s:
        match=s.scalar(select(Match).where(Match.source_key=='csv:2'))
        match.status,match.winner,match.end='finished',match.team_b,'2027-01-01T12:00:00+00:00'
        s.commit()
    pd.testing.assert_frame_equal(frame_at(snapshot,target,at),before)
    assert snapshot['tier_observations'][0]['available_at']==snapshot['available_at']

import pytest
from sqlalchemy import select,text
from sqlalchemy.exc import IntegrityError
from cs2_predictor.db import Tournament,database
from cs2_predictor.ingest import import_rows
from cs2_predictor.tiers import eligible_matches,upsert_tournament
from cs2_predictor.tier_history import install_tier_history,TournamentTierSnapshot,TierHistoryUnavailable

pytestmark=pytest.mark.fast


def row():
    return dict(id=1,team_a_id='a',team_b_id='b',tournament_id='cup',tournament_tier='A',
                start='2026-01-01T10:00:00Z',end='2026-01-01T12:00:00Z',status='finished',winner_id='a',best_of=3)


def test_install_is_explicit_and_never_backfills(tmp_path,monkeypatch):
    factory=database(tmp_path/'history.db')
    with factory() as s:
        import_rows(s,[row()])
        with pytest.raises(TierHistoryUnavailable):
            eligible_matches(s,as_of='2026-01-03T00:00:00Z')
        install_tier_history(s.get_bind())
        assert list(s.scalars(select(TournamentTierSnapshot)))==[]
        assert eligible_matches(s,as_of='2026-01-03T00:00:00Z')==[]


def test_tier_asof_availability_unknown_and_immutable(tmp_path,monkeypatch):
    factory=database(tmp_path/'history.db')
    with factory() as s:
        install_tier_history(s.get_bind())
        monkeypatch.setattr('cs2_predictor.tier_history.utcnow',lambda:'2026-02-01T10:00:00+00:00')
        import_rows(s,[row()])
        assert eligible_matches(s,as_of='2026-02-01T10:00:00Z')==[]
        before={m.id for m in eligible_matches(s,as_of='2026-02-01T11:00:00Z')}
        assert len(before)==1
        first=s.scalar(select(TournamentTierSnapshot))
        assert first.available_at==first.observed_at=='2026-02-01T10:00:00+00:00'
        assert first.available_at>row()['end']
        monkeypatch.setattr('cs2_predictor.tier_history.utcnow',lambda:'2026-02-02T10:00:00+00:00')
        upsert_tournament(s,dict(id='cup',name='Cup',tier='D',tier_present=True),'csv')
        s.commit()
        assert eligible_matches(s)==[]
        assert {m.id for m in eligible_matches(s,as_of='2026-02-01T11:00:00Z')}==before
        assert eligible_matches(s,as_of='2026-02-02T11:00:00Z')==[]
        assert len(list(s.scalars(select(TournamentTierSnapshot))))==2
        with pytest.raises(IntegrityError,match='immutable'):
            s.execute(text("UPDATE tournament_tier_snapshots SET tier='S'"))
            s.commit()
        s.rollback()
        with pytest.raises(IntegrityError,match='immutable'):
            s.execute(text('DELETE FROM tournament_tier_snapshots'))
            s.commit()
        s.rollback()


def test_omitted_tier_does_not_invent_observation(tmp_path,monkeypatch):
    with database(tmp_path/'history.db')() as s:
        install_tier_history(s.get_bind())
        monkeypatch.setattr('cs2_predictor.tier_history.utcnow',lambda:'2026-02-01T10:00:00+00:00')
        import_rows(s,[row()])
        upsert_tournament(s,dict(id='cup',name='Renamed',tier=None,tier_present=False),'csv')
        s.commit()
        assert len(list(s.scalars(select(TournamentTierSnapshot))))==1
        assert s.scalar(select(Tournament)).tier=='A'
        with pytest.raises(ValueError,match='timezone'):
            eligible_matches(s,as_of='2026-02-02')

import pandas as pd
import pytest
from sqlalchemy import select, func

from cs2_predictor.db import DataImport, Match, database
from cs2_predictor.ingest import import_rows, sync


class Client:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail
    def pages(self, endpoint, params):
        self.calls.append((endpoint, params))
        if self.fail and endpoint == "upcoming":
            raise RuntimeError("network failure")
        yield []
    def tournament(self, identifier):
        raise AssertionError("No tournament requests expected")


@pytest.fixture
def session(tmp_path):
    with database(tmp_path / "sync.db")() as session:
        yield session


def checkpoint(session):
    now = pd.Timestamp.now(tz="UTC")
    cutoff = now - pd.Timedelta(hours=3)
    session.add(DataImport(source="pandascore-sync-success", report={"cutoff": cutoff.isoformat(), "history_start": (now-pd.DateOffset(months=6)).isoformat()}))
    session.commit()
    return cutoff


def since(client):
    return pd.Timestamp(client.calls[0][1]["range[begin_at]"].split(",")[0])


def test_first_sync_full_then_uses_successful_watermark(session):
    first = Client()
    sync(session, client=first)
    saved = session.scalar(select(DataImport).where(DataImport.source == "pandascore-sync-success"))
    second = Client()
    sync(session, client=second)
    assert since(second) == pd.Timestamp(saved.report["cutoff"]) - pd.Timedelta(days=2)
    assert since(second) > since(first) + pd.Timedelta(days=150)


def test_explicit_full_and_expanded_window_ignore_watermark(session):
    cutoff = checkpoint(session)
    full = Client()
    sync(session, client=full, full=True)
    assert since(full) < cutoff - pd.Timedelta(days=170)
    expanded = Client()
    sync(session, months=9, client=expanded)
    assert since(expanded) < cutoff - pd.Timedelta(days=260)


def test_failure_does_not_advance_checkpoint(session):
    old = checkpoint(session)
    with pytest.raises(RuntimeError):
        sync(session, client=Client(fail=True))
    saved = list(session.scalars(select(DataImport).where(DataImport.source == "pandascore-sync-success")))
    assert len(saved) == 1 and pd.Timestamp(saved[0].report["cutoff"]) == old


def panda(identifier, start, status, end=None):
    return dict(id=identifier, begin_at=start, end_at=end, status=status, number_of_games=3,
                winner={"id": 1} if status == "finished" else None,
                opponents=[{"type": "Team", "opponent": {"id": n, "name": str(n)}} for n in (1,2)], tournament={"id": 8, "name": "Cup", "tier": "B"})


def test_legacy_uses_finished_not_future_fixture_date(session):
    now = pd.Timestamp.now(tz="UTC")
    past = now-pd.Timedelta(days=1)
    import_rows(session, [panda(1, past.isoformat(), "finished", (past+pd.Timedelta(hours=2)).isoformat()),
                          panda(2, (now+pd.Timedelta(days=30)).isoformat(), "not_started")], "pandascore")
    client = Client()
    sync(session, client=client)
    assert since(client) == past-pd.Timedelta(days=2)


def test_older_pending_result_refreshed_without_reimporting_full_window(session):
    cutoff = checkpoint(session)
    start = cutoff-pd.Timedelta(days=20)
    import_rows(session, [panda(17, start.isoformat(), "not_started")], "pandascore")
    class LateResult(Client):
        def pages(self, endpoint, params):
            self.calls.append((endpoint, params))
            yield [panda(17, start.isoformat(), "finished", (start+pd.Timedelta(hours=2)).isoformat())] if params.get("filter[id]") == "17" else []
    client = LateResult()
    sync(session, client=client)
    assert since(client) == cutoff-pd.Timedelta(days=2)
    assert any(params.get("filter[id]") == "17" for _,params in client.calls)
    assert session.scalar(select(Match)).status == "finished"
    assert session.scalar(select(func.count()).select_from(Match)) == 1

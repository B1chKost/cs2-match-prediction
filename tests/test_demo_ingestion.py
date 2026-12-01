import hashlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import func, select

from cs2_predictor.db import Match, RawMatch
from cs2_predictor.ingest import import_rows
from demo_ingestion.availability import available_before
from demo_ingestion.coverage import coverage_report
from demo_ingestion.download import download
from demo_ingestion.http import PublicHTTP
from demo_ingestion.index import index_records, register_source, select_files
from demo_ingestion.matching import link_demo, sync_match_maps
from demo_ingestion.models import DemoFile, DemoMatchLink, MatchMap, ParserRun, demo_database
from demo_ingestion.parser import Player, add_round_number, export_table, parse_demo

DATA = b"PBDEMS2\x00" + b"unit-test-payload" * 10


@pytest.fixture
def session(tmp_path):
    with demo_database(tmp_path / "test.db")() as session:
        yield session


def indexed(session, **overrides):
    source = register_source(session, "unit", "https://example.org", "cc-by-4.0", True)
    record = dict(revision="pinned", source_path="map.dem", url="https://example.org/map.dem",
                  size_bytes=len(DATA), expected_sha256=hashlib.sha256(DATA).hexdigest(),
                  source_series_id="source:series:123", map_number=1, map_name="de_nuke",
                  played_at="2026-04-01T10:00:00+00:00", tournament="Unit Cup", team_ids=["source:team:1", "source:team:2"])
    record.update(overrides)
    index_records(session, source, [record])
    return session.scalar(select(DemoFile))


class Response:
    def __init__(self, payload=DATA, status=200, headers=None):
        self.payload, self.status_code, self.headers = payload, status, headers or {}
    def iter_content(self, _):
        yield self.payload
    def close(self):
        pass
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass


class HTTP:
    def __init__(self, response=None):
        self.response, self.calls = response or Response(), []
    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def test_download_and_repeat_no_network(session, tmp_path):
    demo = indexed(session)
    http = HTTP()
    first = download(session, demo, tmp_path, http=http)
    second = download(session, demo, tmp_path, http=http)
    assert first["status"] == "downloaded" and second["status"] == "already_verified"
    assert len(http.calls) == 1
    assert demo.sha256 == hashlib.sha256(DATA).hexdigest()
    assert Path(demo.local_path).read_bytes() == DATA


def test_local_integrity_when_source_has_no_published_hash(session, tmp_path):
    demo = indexed(session, expected_sha256=None)
    download(session, demo, tmp_path, http=HTTP())
    Path(demo.local_path).write_bytes(DATA[:-1] + b"X")
    with pytest.raises(ValueError, match="SHA-256"):
        download(session, demo, tmp_path, http=HTTP())


def test_resume_correct_range(session, tmp_path):
    demo = indexed(session)
    (tmp_path / f"{demo.id}.dem.part").write_bytes(DATA[:17])
    http = HTTP(Response(DATA[17:], 206, {"Content-Range": f"bytes 17-{len(DATA)-1}/{len(DATA)}"}))
    download(session, demo, tmp_path, http=http)
    assert http.calls[0][1]["headers"]["Range"] == "bytes=17-"
    assert Path(demo.local_path).read_bytes() == DATA


def test_ignored_range_restarts(session, tmp_path):
    demo = indexed(session)
    (tmp_path / f"{demo.id}.dem.part").write_bytes(DATA[:17])
    download(session, demo, tmp_path, http=HTTP(Response(DATA, 200)))
    assert Path(demo.local_path).read_bytes() == DATA


def test_invalid_range_refused(session, tmp_path):
    demo = indexed(session)
    (tmp_path / f"{demo.id}.dem.part").write_bytes(DATA[:17])
    with pytest.raises(ValueError, match="Content-Range"):
        download(session, demo, tmp_path, http=HTTP(Response(DATA[17:], 206, {"Content-Range": "bytes 0-1/2"})))
    assert demo.status == "failed" and not (tmp_path / f"{demo.id}.dem").exists()


@pytest.mark.parametrize("kind", ["checksum", "size", "magic"])
def test_invalid_files_are_not_marked_downloaded(session, tmp_path, kind):
    demo = indexed(session, expected_sha256="a"*64 if kind == "checksum" else hashlib.sha256(DATA).hexdigest())
    data = DATA[:-1] if kind == "size" else (b"NOTDEMO!" + DATA[8:] if kind == "magic" else DATA)
    with pytest.raises(ValueError):
        download(session, demo, tmp_path, http=HTTP(Response(data)))
    assert demo.status == "failed"


def test_download_budget_and_unapproved_source(session, tmp_path):
    demo = indexed(session)
    http = HTTP()
    with pytest.raises(ValueError, match="budget"):
        download(session, demo, tmp_path, max_bytes=1, http=http)
    from demo_ingestion.models import DemoSource
    session.get(DemoSource, demo.source_id).downloads_allowed = False
    session.commit()
    with pytest.raises(ValueError, match="approved"):
        download(session, demo, tmp_path, http=http)
    assert not http.calls


def test_public_http_rate_limit_no_credentials():
    calls, sleeps = [], []
    class Client:
        def get(self, url, **kwargs):
            calls.append(kwargs)
            return Response(status=429, headers={"Retry-After": "0"}) if len(calls) == 1 else Response()
    PublicHTTP(Client(), sleeps.append).get("https://example.org/demo")
    assert len(calls) == 2
    assert all("Authorization" not in c.get("headers", {}) for c in calls)


def test_index_idempotency_and_filters_use_ids(session):
    indexed(session)
    indexed(session)
    assert session.scalar(select(func.count()).select_from(DemoFile)) == 1
    assert len(select_files(session, since="2026-03-01T00:00:00Z", until="2026-05-01T00:00:00Z", tournament="Unit Cup", team_id="source:team:1")) == 1
    assert select_files(session, team_id="Alpha") == []
    assert select_files(session, since="2026-05-01T00:00:00Z") == []
    assert session.scalar(select(DemoMatchLink)).status == "needs_review"


def add_match(session):
    import_rows(session, [dict(id="1", team_a_id="a", team_b_id="b", team_a_name="Same Name", team_b_name="Same Name",
                              start="2026-04-01T10:00:00Z", end="2026-04-01T12:00:00Z", status="finished",
                              winner_id="a", best_of=3, tournament_id="cup", tournament_tier="A")])
    match = session.scalar(select(Match))
    match.source_key = "pandascore:1"
    session.add(RawMatch(source_key="pandascore:1", payload_hash="test", payload={"games": [{"id": 77, "position": 1, "status": "finished"}]}))
    session.commit()
    sync_match_maps(session)
    return session.scalar(select(MatchMap))


def test_matching_requires_explicit_review_and_preserves_map_id(session):
    demo, slot = indexed(session), add_match(session)
    sync_match_maps(session)
    assert session.scalar(select(func.count()).select_from(MatchMap)) == 1
    with pytest.raises(ValueError, match="Automatic"):
        link_demo(session, demo.id, slot.id, "name match", "test", manual=False)
    with pytest.raises(ValueError, match="evidence"):
        link_demo(session, demo.id, slot.id, "", "test")
    link_demo(session, demo.id, slot.id, "Reviewed external stable-ID crosswalk for unit fixture", "unit-test")
    report = coverage_report(session)
    assert report["matched_matches"] == report["matched_tier12_maps"] == 1
    assert report["missing_known_maps"] == 0
    assert report["tiers"]["Tier-1"]["with_demo"] == 1


def test_map_mismatch_cannot_be_confirmed(session):
    demo, slot = indexed(session, map_number=2), add_match(session)
    with pytest.raises(ValueError, match="position"):
        link_demo(session, demo.id, slot.id, "evidence", "reviewer")


def test_unknown_publication_time_is_not_backdated(session):
    demo = indexed(session)
    assert not available_before(demo, "2026-04-02T00:00:00Z")
    demo.published_at = "2026-04-03T00:00:00+00:00"
    assert not available_before(demo, "2026-04-02T00:00:00Z")
    assert not available_before(demo, "2026-04-03T00:00:00Z")
    assert available_before(demo, "2026-04-04T00:00:00Z")


def test_round_intervals_do_not_assign_warmup_or_future_round():
    pl = pytest.importorskip("polars")
    rounds = pl.DataFrame({"round_num": [1, 2], "start_tick": [10, 40], "end_tick": [30, 60]})
    events = pl.DataFrame({"tick": [5, 10, 30, 35, 40, 65]})
    result = add_round_number(events, rounds)
    assert result["round_num"].to_list() == [None, 1, 1, None, 2, None]


def test_float_steamids_refused_and_integer_ids_preserved(tmp_path):
    pl = pytest.importorskip("polars")
    path = tmp_path / "players.parquet"
    with pytest.raises(ValueError, match="Floating-point"):
        export_table(pl.DataFrame({"steamid": [float(76561198000000001)]}), path)
    export_table(pl.DataFrame({"steamid": [76561198000000001]}, schema={"steamid": pl.UInt64}), path)
    assert pl.read_parquet(path)["steamid"].to_list() == ["76561198000000001"]


def test_parser_adapter_exports_versioned_events_idempotently(session, tmp_path):
    pytest.importorskip("awpy")
    pl = pytest.importorskip("polars")
    demo = indexed(session)
    download(session, demo, tmp_path / "raw", http=HTTP())
    rounds = pl.DataFrame({"round_num": [1], "start_tick": [0], "freeze_end_tick": [20], "end_tick": [500], "winner_side": ["ct"]})
    players = pl.DataFrame({"steamid": [76561198000000001, 76561198000000002], "name": ["same", "same"]}, schema={"steamid": pl.UInt64, "name": pl.String})
    class Parsed:
        header = {"map_name": "de_nuke"}
        def __getattr__(self, name):
            return rounds if name == "rounds" else players if name == "players" else pl.DataFrame({"tick": [100]})
        def snapshots(self, **kwargs):
            assert kwargs == {"ticks": [20]}
            return pl.DataFrame({"tick": [20], "steamid": [76561198000000001], "money": [800]})
    run = parse_demo(session, demo, tmp_path / "parsed", factory=lambda _: Parsed())
    assert run.status == "success", run.error
    assert run.report["quality"]["complete_map_verified"] is False
    assert run.report["quality"]["round_count_matches_source"] is None
    assert "positions" not in run.report["tables"]
    assert run.report["tables"]["freeze_states"]["rows"] == 1
    assert session.scalar(select(func.count()).select_from(Player)) == 2  # never merge equal nicknames
    again = parse_demo(session, demo, tmp_path / "parsed", factory=lambda _: pytest.fail("Should reuse parser run"))
    assert again.id == run.id
    assert session.scalar(select(func.count()).select_from(ParserRun)) == 1


def test_parse_failure_is_recorded_not_reported_as_success(session, tmp_path):
    pytest.importorskip("awpy")
    demo = indexed(session)
    download(session, demo, tmp_path / "raw", http=HTTP())
    def broken(_):
        raise ValueError("Unsupported parser fixture")
    run = parse_demo(session, demo, tmp_path / "parsed", factory=broken)
    assert run.status == "failed" and "Unsupported" in run.error
    assert (Path(run.output_path) / "manifest.json").exists()

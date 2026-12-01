import json
import sqlite3

import pandas as pd
import pytest
from sqlalchemy import func, select, text

from cs2_predictor.db import Match, Tournament, database
from cs2_predictor.ingest import PandaScore, import_rows, sync
from cs2_predictor.modeling import forecast, train
from cs2_predictor.tiers import TIER_POLICY, eligible_matches, normalize_tier, tier_summary


@pytest.fixture
def session(tmp_path):
    with database(tmp_path / "tiers.db")() as session:
        yield session


def row(identifier, tier, tournament_id=None):
    start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=2)
    return {"id": str(identifier), "team_a_id": "a", "team_b_id": "b",
            "team_a_name": "Alpha", "team_b_name": "Beta", "status": "finished",
            "start": start.isoformat(), "end": (start + pd.Timedelta(hours=2)).isoformat(),
            "winner_id": "a", "best_of": 3, "tournament_id": tournament_id or str(identifier),
            "tournament_name": f"Cup {identifier}", "tournament_tier": tier}


@pytest.mark.parametrize("value,expected", [("s", "S"), (" A ", "A"), ("B", "B"), ("C", "C"), ("D", "D"), (None, None), ("", None), ("tier1", None)])
def test_tier_normalization(value, expected):
    assert normalize_tier(value) == expected


def test_all_saved_but_only_sab_fit_and_feature_history(session, tmp_path, monkeypatch):
    tiers = ["S", "A", "B", "C", "D", None]
    result = import_rows(session, [row(i, tier) for i, tier in enumerate(tiers, 1)])
    assert result["loaded"] == 6
    assert len(eligible_matches(session)) == 3
    summary = tier_summary(session)
    assert summary == {"counts": {"S": 1, "A": 1, "B": 1, "C": 1, "D": 1, "unknown": 1},
                       "tier_1": 2, "tier_2": 1, "training_ready": 3}
    import cs2_predictor.modeling as modeling
    original = modeling.build_features
    histories = []
    def spy(matches, targets=None):
        histories.append({m.id for m in matches})
        return original(matches, targets)
    monkeypatch.setattr(modeling, "build_features", spy)
    monkeypatch.setenv("CS2_ARTIFACTS", str(tmp_path / "artifacts"))
    run = train(session)
    assert run.report["tier_policy"] == TIER_POLICY
    assert sum(run.report["sizes"].values()) == 3
    assert histories[-1] == {m.id for m in eligible_matches(session)}
    future = {**row("upcoming", None), "start": (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)).isoformat(),
              "end": "", "winner_id": "", "status": "not_started"}
    import_rows(session, [future])
    match = session.scalar(select(Match).where(Match.source_key == "csv:upcoming"))
    forecast(session, match)
    assert histories[-1] == {m.id for m in eligible_matches(session)}


def test_changed_tier_no_match_or_tournament_duplicates(session):
    original = row(1, "B")
    import_rows(session, [original])
    match = session.scalar(select(Match))
    identity, tournament_id = match.id, match.tournament_id
    assert len(eligible_matches(session)) == 1
    import_rows(session, [{**original, "tournament_tier": "C"}])
    assert eligible_matches(session) == []
    assert session.get(Match, identity).tournament_id == tournament_id
    import_rows(session, [{**original, "tournament_tier": "A"}])
    assert len(eligible_matches(session)) == 1
    import_rows(session, [{**original, "tournament_tier": None}])
    assert eligible_matches(session) == []
    assert session.scalar(select(func.count()).select_from(Match)) == 1
    assert session.scalar(select(func.count()).select_from(Tournament)) == 1


def test_same_tournament_update_affects_existing_matches(session):
    import_rows(session, [row(1, "B", "shared"), row(2, "B", "shared")])
    assert len(eligible_matches(session)) == 2
    import_rows(session, [row(1, "D", "shared")])
    assert eligible_matches(session) == []
    assert session.scalar(select(func.count()).select_from(Match)) == 2


def test_tournament_namespaces_are_independent(session):
    import_rows(session, [row(1, "B")], source="provider1")
    import_rows(session, [row(1, "D")], source="provider2")
    assert session.scalar(select(func.count()).select_from(Tournament)) == 2
    assert len(eligible_matches(session)) == 1


def test_legacy_model_falls_back_without_loading_unfiltered_artifact(session):
    from types import SimpleNamespace
    future = {**row(1, "S"), "start": (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)).isoformat(),
              "end": "", "winner_id": "", "status": "not_started"}
    import_rows(session, [future])
    legacy = SimpleNamespace(report={}, artifact="should-not-be-loaded.joblib")
    p, name, version, warning, run = forecast(session, session.scalar(select(Match)), legacy)
    assert p == .5 and run is None
    assert "tier-sab" in version
    assert warning


def panda_row(identifier=1, tier=None):
    payload = {"id": identifier, "begin_at": "2026-10-01T10:00:00Z", "end_at": "2026-10-01T12:00:00Z",
               "status": "finished", "number_of_games": 3, "winner": {"id": 1},
               "opponents": [{"type": "Team", "opponent": {"id": i, "name": str(i)}} for i in (1,2)],
               "tournament": {"id": 99, "name": "Cup"}}
    if tier:
        payload["tournament"]["tier"] = tier
    return payload


@pytest.mark.parametrize("forbidden", [False, True])
def test_api_tournament_lookup_cached_and_failure_retains_matches(session, forbidden):
    calls = []
    class Http:
        def get(self, url, **kwargs):
            calls.append(url)
            if url.endswith("/past"):
                return Response(200, [panda_row(1), panda_row(2)])
            if url.endswith("/upcoming"):
                return Response(200, [])
            assert url == "https://api.pandascore.co/tournaments/99"
            return Response(403, {}) if forbidden else Response(200, {"id": 99, "name": "Cup", "tier": "B"})
    reports = sync(session, client=PandaScore("secret", Http(), lambda _: None))
    assert session.scalar(select(func.count()).select_from(Match)) == 2
    assert len(eligible_matches(session)) == (0 if forbidden else 2)
    assert calls.count("https://api.pandascore.co/tournaments/99") == 1
    assert bool(reports[0]["tier_errors"]) == forbidden


class Response:
    def __init__(self, status, payload):
        self.status_code, self.payload, self.headers = status, payload, {"Retry-After": "0"}
    def json(self):
        return self.payload


def test_embedded_tier_avoids_lookup_and_raw_unmodified(session):
    def forbidden(_):
        pytest.fail("Should not fetch an already known embedded tier")
    import_rows(session, [panda_row(tier="A")], "pandascore", tournament_loader=forbidden)
    assert len(eligible_matches(session)) == 1


def test_tournament_lookup_reuses_http_retry():
    responses = iter([Response(429, {}), Response(200, {"id": 99, "tier": "S"})])
    class Http:
        def get(self, *args, **kwargs):
            return next(responses)
    assert PandaScore("token", Http(), lambda _: None).tournament(99)["tier"] == "S"


def test_missing_id_unknown_tier_cannot_enter_training(session, tmp_path, monkeypatch):
    import_rows(session, [{**row(1, "S"), "tournament_id": None}])
    assert tier_summary(session)["counts"]["unknown"] == 1
    assert eligible_matches(session) == []
    monkeypatch.setenv("CS2_ARTIFACTS", str(tmp_path / "artifacts"))
    with pytest.raises(ValueError, match="S/A/B"):
        train(session)


def test_existing_database_migration_preserves_ids_and_backfills(tmp_path):
    path = tmp_path / "legacy.db"
    raw = panda_row(tier="A")
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE teams (id INTEGER PRIMARY KEY, source_key VARCHAR NOT NULL UNIQUE, name VARCHAR NOT NULL);
            INSERT INTO teams VALUES (1, 'pandascore:1', 'Alpha'), (2, 'pandascore:2', 'Beta');
            CREATE TABLE matches (id INTEGER PRIMARY KEY, source_key VARCHAR NOT NULL UNIQUE,
                team_a INTEGER NOT NULL REFERENCES teams(id), team_b INTEGER NOT NULL REFERENCES teams(id),
                start VARCHAR NOT NULL, end VARCHAR, status VARCHAR NOT NULL, winner INTEGER REFERENCES teams(id),
                best_of INTEGER, demo BOOLEAN NOT NULL, updated_at VARCHAR NOT NULL);
            INSERT INTO matches VALUES (42, 'pandascore:1', 1, 2, '2026-10-01T10:00:00+00:00', '2026-10-01T12:00:00+00:00', 'finished', 1, 3, 0, '2026-10-01T12:00:00+00:00');
            CREATE TABLE raw_matches (id INTEGER PRIMARY KEY, source_key VARCHAR NOT NULL, payload_hash VARCHAR NOT NULL,
                payload JSON NOT NULL, received_at VARCHAR NOT NULL, UNIQUE(source_key, payload_hash));
        """)
        connection.execute("INSERT INTO raw_matches VALUES (1, 'pandascore:1', 'hash', ?, '2026-10-01T12:00:00Z')", (json.dumps(raw),))
    for _ in range(2):
        with database(path)() as session:
            match = session.get(Match, 42)
            assert session.get(Tournament, match.tournament_id).tier == "A"
            assert session.scalar(select(func.count()).select_from(Match)) == 1
            assert session.execute(text("PRAGMA foreign_key_check")).all() == []

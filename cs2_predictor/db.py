import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import (JSON, Boolean, Column, Float, ForeignKey, Integer, String,
                        Text, UniqueConstraint, create_engine, event, inspect, text)
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()
Base = declarative_base()


def utcnow():
    return datetime.now(timezone.utc).isoformat()


class Team(Base):
    __tablename__ = "teams"
    id = Column(Integer, primary_key=True)
    source_key = Column(String, unique=True, nullable=False)
    name = Column(String, nullable=False)


class Tournament(Base):
    __tablename__ = "tournaments"
    id = Column(Integer, primary_key=True)
    source_key = Column(String, unique=True, nullable=False)
    name = Column(String, nullable=False)
    tier = Column(String, index=True)


class Match(Base):
    __tablename__ = "matches"
    id = Column(Integer, primary_key=True)
    source_key = Column(String, unique=True, nullable=False)
    tournament_id = Column(Integer, ForeignKey("tournaments.id"), index=True)
    team_a = Column(Integer, ForeignKey("teams.id"), nullable=False)
    team_b = Column(Integer, ForeignKey("teams.id"), nullable=False)
    start = Column(String, index=True, nullable=False)
    end = Column(String, index=True)
    status = Column(String, nullable=False)
    winner = Column(Integer, ForeignKey("teams.id"))
    best_of = Column(Integer)
    demo = Column(Boolean, nullable=False, default=False, index=True)
    updated_at = Column(String, nullable=False, default=utcnow)


class Odds(Base):
    __tablename__ = "odds"
    id = Column(Integer, primary_key=True)
    match_id = Column(Integer, ForeignKey("matches.id"), nullable=False)
    bookmaker = Column(String, nullable=False)
    odds_a = Column(Float, nullable=False)
    odds_b = Column(Float, nullable=False)
    captured_at = Column(String, nullable=False, default=utcnow)


class ModelRun(Base):
    __tablename__ = "model_runs"
    id = Column(String, primary_key=True)
    created_at = Column(String, nullable=False, default=utcnow)
    demo = Column(Boolean, nullable=False)
    model_name = Column(String, nullable=False)
    trained_until = Column(String, nullable=False)
    artifact = Column(String, nullable=False)
    report = Column(JSON, nullable=False)


class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True)
    match_id = Column(Integer, ForeignKey("matches.id"), nullable=False, index=True)
    odds_id = Column(Integer, ForeignKey("odds.id"))
    run_id = Column(String, ForeignKey("model_runs.id"))
    model_name = Column(String, nullable=False)
    model_version = Column(String, nullable=False)
    probability_a = Column(Float, nullable=False)
    created_at = Column(String, nullable=False, default=utcnow, index=True)
    warning = Column(Text)
    outcome = Column(Integer)
    settled_at = Column(String)


class DataImport(Base):
    __tablename__ = "data_imports"
    id = Column(Integer, primary_key=True)
    source = Column(String, nullable=False)
    created_at = Column(String, nullable=False, default=utcnow)
    report = Column(JSON, nullable=False)


class RawMatch(Base):
    __tablename__ = "raw_matches"
    __table_args__ = (UniqueConstraint("source_key", "payload_hash"),)
    id = Column(Integer, primary_key=True)
    source_key = Column(String, nullable=False)
    payload_hash = Column(String, nullable=False)
    payload = Column(JSON, nullable=False)
    received_at = Column(String, nullable=False, default=utcnow)


def database(path=None):
    path = Path(path or os.getenv("CS2_DB", "data/cs2.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path.as_posix()}", connect_args={"timeout": 30})

    @event.listens_for(engine, "connect")
    def foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    # create_all does not alter an existing SQLite table. Preserve IDs and FKs.
    migrated = "tournament_id" not in {c["name"] for c in inspect(engine).get_columns("matches")}
    if migrated:
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE matches ADD COLUMN tournament_id INTEGER REFERENCES tournaments(id)"))
            connection.execute(text("CREATE INDEX IF NOT EXISTS ix_matches_tournament_id ON matches(tournament_id)"))
    factory = sessionmaker(engine, expire_on_commit=False)
    if migrated:
        from .tiers import backfill_tournaments
        with factory() as session:
            backfill_tournaments(session)
    return factory

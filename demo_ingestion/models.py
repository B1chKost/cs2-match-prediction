from sqlalchemy import JSON, Boolean, Column, ForeignKey, Integer, String, Text, UniqueConstraint

from cs2_predictor.db import Base, database, utcnow


class DemoSource(Base):
    __tablename__ = "demo_sources"
    id = Column(Integer, primary_key=True)
    name = Column(String, unique=True, nullable=False)
    url = Column(String, nullable=False)
    license = Column(String)
    downloads_allowed = Column(Boolean, default=False, nullable=False)
    details = Column(JSON, default=dict, nullable=False)
    checked_at = Column(String, default=utcnow, nullable=False)


class DemoFile(Base):
    __tablename__ = "demo_files"
    __table_args__ = (UniqueConstraint("source_id", "revision", "source_path"),)
    id = Column(Integer, primary_key=True)
    source_id = Column(Integer, ForeignKey("demo_sources.id"), nullable=False)
    revision = Column(String, nullable=False)
    source_path = Column(String, nullable=False)
    url = Column(String, nullable=False)
    size_bytes = Column(Integer, nullable=False)
    expected_sha256 = Column(String)
    sha256 = Column(String)
    source_series_id = Column(String, index=True)
    map_number = Column(Integer)
    map_name = Column(String)
    played_at = Column(String, index=True)
    published_at = Column(String)
    first_seen_at = Column(String, default=utcnow, nullable=False)
    tournament = Column(String)
    team_ids = Column(JSON, default=list, nullable=False)
    metadata_json = Column(JSON, default=dict, nullable=False)
    status = Column(String, default="indexed", nullable=False)
    local_path = Column(String)
    error = Column(Text)
    downloaded_at = Column(String)


class MatchMap(Base):
    __tablename__ = "match_maps"
    __table_args__ = (UniqueConstraint("match_id", "map_number"),)
    id = Column(Integer, primary_key=True)
    match_id = Column(Integer, ForeignKey("matches.id"), nullable=False, index=True)
    source_key = Column(String, unique=True, nullable=False)
    map_number = Column(Integer, nullable=False)
    map_name = Column(String)
    status = Column(String)
    begin_at = Column(String)
    end_at = Column(String)
    metadata_json = Column(JSON, default=dict, nullable=False)


class DemoMatchLink(Base):
    __tablename__ = "demo_match_links"
    __table_args__ = (UniqueConstraint("demo_file_id"),)
    id = Column(Integer, primary_key=True)
    demo_file_id = Column(Integer, ForeignKey("demo_files.id"), nullable=False)
    match_map_id = Column(Integer, ForeignKey("match_maps.id"))
    status = Column(String, default="needs_review", nullable=False)
    method = Column(String)
    evidence = Column(JSON, default=dict, nullable=False)
    reviewed_at = Column(String)


class ParserRun(Base):
    __tablename__ = "parser_runs"
    id = Column(String, primary_key=True)
    demo_file_id = Column(Integer, ForeignKey("demo_files.id"), nullable=False, index=True)
    parser_name = Column(String, nullable=False, default="awpy")
    parser_version = Column(String, nullable=False)
    schema_version = Column(String, nullable=False)
    input_sha256 = Column(String, nullable=False)
    config = Column(JSON, nullable=False)
    started_at = Column(String, default=utcnow, nullable=False)
    finished_at = Column(String)
    status = Column(String, nullable=False)
    output_path = Column(String)
    report = Column(JSON, default=dict, nullable=False)
    error = Column(Text)


def demo_database(path=None):
    # Importing this module registers additive tables on the existing Base.
    return database(path)

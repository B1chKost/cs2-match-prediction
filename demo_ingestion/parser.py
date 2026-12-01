import json
import uuid
from importlib.metadata import version
from pathlib import Path

from sqlalchemy import Column, String, select

from cs2_predictor.db import Base, utcnow
from . import SCHEMA_VERSION
from .download import sha256, verify
from .models import ParserRun


class Player(Base):
    __tablename__ = "players"
    id = Column(String, primary_key=True)  # steam:<uint64>, never nickname or float
    name = Column(String)
    first_seen_at = Column(String, default=utcnow, nullable=False)


DEFAULT_DATASETS = ("rounds", "kills", "damages", "players", "stats", "round_economy",
                    "blinds", "bomb", "smokes", "fires", "item_events")


def add_round_number(frame, rounds):
    """Tick-interval attribution only; warmup/post-round events remain unassigned."""
    import polars as pl
    if "tick" not in frame.columns or "round_num" in frame.columns or frame.is_empty():
        return frame
    if not {"start_tick", "end_tick", "round_num"}.issubset(rounds.columns):
        return frame
    bounds = rounds.select(pl.col("start_tick").alias("_round_start"), pl.col("end_tick").alias("_round_end"), "round_num").drop_nulls().sort("_round_start")
    if bounds.is_empty():
        return frame
    result = frame.sort("tick").join_asof(bounds, left_on="tick", right_on="_round_start", strategy="backward")
    return result.with_columns(pl.when(pl.col("tick") <= pl.col("_round_end")).then(pl.col("round_num")).otherwise(None).alias("round_num")).drop("_round_start", "_round_end")


def export_table(frame, path, rounds=None):
    import polars as pl
    if not isinstance(frame, pl.DataFrame):
        raise ValueError("Expected an observed Polars DataFrame from Awpy")
    for column in frame.columns:
        if "steamid" in column.lower():
            if frame.schema[column] in {pl.Float32, pl.Float64}:
                raise ValueError("Floating-point SteamID is unsafe; refusing lossy identity")
            frame = frame.with_columns(pl.col(column).cast(pl.String))
    if rounds is not None:
        frame = add_round_number(frame, rounds)
    frame.write_parquet(path, compression="zstd")
    return {"rows": frame.height, "columns": {name: str(dtype) for name, dtype in frame.schema.items()},
            "null_counts": dict(zip(frame.columns, frame.null_count().row(0))), "bytes": path.stat().st_size,
            "sha256": sha256(path)}


def parse_demo(session, demo_file, root="data/demo_pipeline/parsed", positions_seconds=None,
               position_max_rows=100_000, grenades=False, factory=None):
    """Awpy adapter. Optional unavailable tables are reported, never fabricated."""
    if demo_file.status != "downloaded" or not demo_file.local_path:
        raise ValueError("Download and verify a demo before parsing")
    digest = verify(demo_file.local_path, demo_file)
    parser_version = version("awpy")
    config = {"positions_seconds": positions_seconds, "position_max_rows": position_max_rows,
              "grenades": grenades, "freeze_states": True, "datasets": list(DEFAULT_DATASETS)}
    if positions_seconds is not None and (positions_seconds < 1 or position_max_rows < 1):
        raise ValueError("Positions require stride >=1 second and a positive row budget")
    existing = session.scalars(select(ParserRun).where(ParserRun.demo_file_id == demo_file.id, ParserRun.input_sha256 == digest,
                                                       ParserRun.parser_version == parser_version, ParserRun.schema_version == SCHEMA_VERSION,
                                                       ParserRun.status == "success"))
    for previous in existing:
        if previous.config == config and previous.output_path and (Path(previous.output_path) / "manifest.json").exists():
            manifest = json.loads((Path(previous.output_path) / "manifest.json").read_text(encoding="utf-8"))
            if all((Path(previous.output_path) / f"{name}.parquet").exists()
                   and table.get("sha256") == sha256(Path(previous.output_path) / f"{name}.parquet")
                   for name, table in manifest["tables"].items()):
                return previous
    run = ParserRun(id=uuid.uuid4().hex, demo_file_id=demo_file.id, parser_version=parser_version,
                    schema_version=SCHEMA_VERSION, input_sha256=digest, config=config, status="running")
    session.add(run)
    session.commit()
    output = Path(root).resolve() / str(demo_file.id) / run.id
    output.mkdir(parents=True, exist_ok=False)
    run.output_path = str(output)
    report = {"tables": {}, "unavailable": {}, "quality": {}, "input_sha256": digest,
              "parser": "awpy", "parser_version": parser_version, "schema_version": SCHEMA_VERSION,
              "source_id": demo_file.source_id, "revision": demo_file.revision, "source_path": demo_file.source_path,
              "played_at": demo_file.played_at, "published_at": demo_file.published_at,
              "first_seen_at": demo_file.first_seen_at, "config": config}
    try:
        if factory is None:
            from awpy import Demo
            factory = Demo
        parsed = factory(demo_file.local_path)
        report["header"] = parsed.header
        observed_map = parsed.header.get("map_name")
        if demo_file.map_name and observed_map and demo_file.map_name != observed_map:
            raise ValueError("Parsed map name differs from source metadata")
        rounds = parsed.rounds
        if rounds.is_empty():
            raise ValueError("No rounds reconstructed; partial or incompatible demo")
        report["quality"]["rounds"] = rounds.height
        expected = demo_file.metadata_json.get("rounds_played")
        report["quality"]["source_rounds"] = expected
        report["quality"]["round_count_matches_source"] = rounds.height == expected if expected is not None else None
        for name in [*DEFAULT_DATASETS, *(["grenades"] if grenades else [])]:
            try:
                frame = rounds if name == "rounds" else getattr(parsed, name)
                report["tables"][name] = export_table(frame, output / f"{name}.parquet", None if name == "rounds" else rounds)
                if name == "players":
                    for player in frame.to_dicts():
                        steamid = player.get("steamid")
                        if isinstance(steamid, int) and steamid > 0:
                            key = f"steam:{steamid}"
                            if session.get(Player, key) is None:
                                session.add(Player(id=key, name=player.get("name")))
                    report["quality"]["observed_players"] = frame.height
            except Exception as exc:
                report["unavailable"][name] = str(exc)
                if name in {"rounds", "kills", "players"}:
                    raise ValueError(f"Required table {name} failed: {exc}") from exc
        try:
            ticks = rounds["freeze_end_tick"].drop_nulls().unique().to_list()
            if len(ticks) > 128:
                raise ValueError("Freeze-end snapshot budget exceeded (128 ticks)")
            if ticks:
                frame = parsed.snapshots(ticks=ticks)
                report["tables"]["freeze_states"] = export_table(frame, output / "freeze_states.parquet", rounds)
                if "steamid" in frame.columns:
                    report["quality"]["freeze_state_player_ids"] = sorted({str(v) for v in frame["steamid"].drop_nulls().to_list() if str(v) != "0"})
            else:
                report["unavailable"]["freeze_states"] = "No observed freeze-end ticks"
        except Exception as exc:
            report["unavailable"]["freeze_states"] = str(exc)
        if positions_seconds is not None:
            rate = float(parsed.tick_rate)
            start, end = rounds["start_tick"].drop_nulls().min(), rounds["end_tick"].max()
            estimate = ((end-start)/rate/positions_seconds+1) * max(report["quality"].get("observed_players", 10), 10)
            if estimate > position_max_rows:
                raise ValueError("Estimated positional rows exceed explicit budget")
            frame = parsed.snapshots(seconds=positions_seconds, start_tick=int(start), end_tick=int(end))
            if frame.height > position_max_rows:
                raise ValueError("Actual positional rows exceed explicit budget")
            report["tables"]["positions"] = export_table(frame, output / "positions.parquet", rounds)
        report["quality"]["participant_identity_check"] = "Observed SteamIDs preserved; tournament/team membership requires reviewed crosswalk"
        report["quality"]["complete_map_verified"] = False  # Requires authoritative score/participants, not just a readable header.
        run.status = "success"
    except Exception as exc:
        run.status, run.error = "failed", str(exc)
    run.report, run.finished_at = report, utcnow()
    (output / "manifest.json").write_text(json.dumps({**report, "status": run.status, "error": run.error}, indent=2, default=str), encoding="utf-8")
    session.commit()
    return run

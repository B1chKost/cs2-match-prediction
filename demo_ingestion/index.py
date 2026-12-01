import io
import json
from pathlib import Path
from urllib.parse import quote

import pandas as pd
from sqlalchemy import select

from cs2_predictor.db import utcnow
from .http import PublicHTTP, small_bytes
from .models import DemoFile, DemoMatchLink, DemoSource


def register_source(session, name, url, license_name, allowed=False, details=None):
    source = session.scalar(select(DemoSource).where(DemoSource.name == name))
    if source is None:
        source = DemoSource(name=name)
        session.add(source)
    source.url, source.license, source.downloads_allowed = url, license_name, allowed
    source.details, source.checked_at = details or {}, utcnow()
    session.flush()
    return source


def index_records(session, source, records):
    count = {"new": 0, "existing": 0}
    for record in records:
        if not record["source_path"].lower().endswith(".dem") or record["size_bytes"] <= 8:
            raise ValueError("Manifest requires a .dem path and positive size")
        if not record["url"].startswith("https://"):
            raise ValueError("Only public HTTPS sources are supported")
        values = {key: record.get(key) for key in ["source_series_id", "map_number", "map_name", "played_at", "published_at", "tournament", "expected_sha256"]}
        values.update(url=record["url"], size_bytes=int(record["size_bytes"]), team_ids=record.get("team_ids", []), metadata_json=record.get("metadata", {}))
        demo = session.scalar(select(DemoFile).filter_by(source_id=source.id, revision=record["revision"], source_path=record["source_path"]))
        if demo is None:
            demo = DemoFile(source_id=source.id, revision=record["revision"], source_path=record["source_path"], **values)
            session.add(demo)
            session.flush()
            session.add(DemoMatchLink(demo_file_id=demo.id, status="needs_review", evidence={"reason": "No authoritative PandaScore crosswalk supplied"}))
            count["new"] += 1
        else:
            for key, value in values.items():
                setattr(demo, key, value)
            count["existing"] += 1
    session.commit()
    return count


def index_hf(session, repo, http=None, cache="data/demo_pipeline/index", metadata_budget=32_000_000):
    """Pinned HF tree plus its own metadata Parquet; no third-party scraping."""
    http = http or PublicHTTP()
    info = json.loads(small_bytes(http, f"https://huggingface.co/api/datasets/{repo}", 8_000_000))
    revision = info["sha"]
    license_name = (info.get("cardData") or {}).get("license")
    source = register_source(session, f"hf:{repo}", f"https://huggingface.co/datasets/{repo}", license_name,
                             allowed=license_name in {"cc-by-4.0", "cc0-1.0", "mit"} and info.get("gated") is False,
                             details={"revision": revision, "gated": info.get("gated"), "license_basis": "publisher-declared dataset license; upstream rights not independently verified"})
    folder = Path(cache) / repo.replace("/", "__") / revision
    folder.mkdir(parents=True, exist_ok=True)
    files, url = [], f"https://huggingface.co/api/datasets/{repo}/tree/{revision}?recursive=true&limit=1000"
    for _ in range(100):
        with http.get(url) as response:
            files.extend(f for f in response.json() if f["type"] == "file")
            url = response.links.get("next", {}).get("url")
        if not url:
            break
    else:
        raise ValueError("Inventory pagination budget exhausted")
    (folder / "files.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
    # This adapter requires explicit per-map metadata, not filename-derived dates/teams.
    metadata_files = [f for f in files if f["path"].startswith("data/metadata-") and f["path"].endswith(".parquet")]
    if sum(f["size"] for f in metadata_files) > metadata_budget:
        raise ValueError("Metadata budget exceeded")
    frames = []
    for f in metadata_files:
        local = folder / Path(f["path"]).name
        if not local.exists() or local.stat().st_size != f["size"]:
            url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(f['path'], safe='/')}"
            local.write_bytes(small_bytes(http, url, min(metadata_budget, f["size"] + 1)))
        frames.append(pd.read_parquet(local, columns=["file_name", "match_id", "match_date", "map_index", "map_name", "event", "team1", "team2"]))
    metadata = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    by_path = {r["file_name"]: r for r in metadata.to_dict("records")}
    records = []
    for f in files:
        if not f["path"].lower().endswith(".dem"):
            continue
        row = by_path.get(f["path"], {})
        date = row.get("match_date")
        # The chosen dataset declares UTC. Do not generalize this assumption to other sources.
        date = pd.Timestamp(date) if date is not None else None
        if date is not None and date.tzinfo is None:
            date = date.tz_localize("UTC")
        records.append({"revision": revision, "source_path": f["path"],
                        "url": f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(f['path'], safe='/')}",
                        "size_bytes": f["size"], "expected_sha256": (f.get("lfs") or {}).get("oid"),
                        "source_series_id": str(row["match_id"]) if row else None,
                        "map_number": int(row["map_index"]) if row else None,
                        "map_name": row.get("map_name"), "played_at": date.tz_convert("UTC").isoformat() if date is not None else None,
                        "tournament": row.get("event"), "team_ids": [],
                        "metadata": {"team_names": [row.get("team1"), row.get("team2")], "match_id_namespace": "hltv", "publication_time_known": False}})
    result = index_records(session, source, records)
    return {**result, "source_id": source.id, "revision": revision, "dem_count": len(records), "metadata_rows": len(metadata), "metadata_bytes": sum(f["size"] for f in metadata_files)}


def select_files(session, source_id=None, since=None, until=None, tournament=None, team_id=None):
    statement = select(DemoFile)
    if source_id is not None:
        statement = statement.where(DemoFile.source_id == source_id)
    if since:
        statement = statement.where(DemoFile.played_at >= pd.Timestamp(since).tz_convert("UTC").isoformat())
    if until:
        statement = statement.where(DemoFile.played_at < pd.Timestamp(until).tz_convert("UTC").isoformat())
    if tournament:
        statement = statement.where(DemoFile.tournament == tournament)
    rows = list(session.scalars(statement.order_by(DemoFile.played_at, DemoFile.id)))
    return [row for row in rows if team_id is None or str(team_id) in row.team_ids]

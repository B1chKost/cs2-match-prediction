"""Bounded archived technical smoke-test; never trains production models."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sqlalchemy import select

from cs2_predictor.db import ModelRun, utcnow
from demo_ingestion.coverage import coverage_report
from demo_ingestion.download import download, sha256
from demo_ingestion.models import DemoFile, DemoSource, demo_database
from demo_ingestion.parser import parse_demo


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--execute-archived-smoke", action="store_true")
    args = cli.parse_args()
    path = Path("data/demo_pipeline/pilot.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"started_at": utcnow(), "kind": "ARCHIVED_TECHNICAL_SMOKE_NOT_ML", "raw_budget_bytes": 512 * 1024**2, "files": []}
    with demo_database()() as session:
        source = session.scalar(select(DemoSource).where(DemoSource.name == "hf:blanchon/opencs2_dataset_demo"))
        if not source:
            raise ValueError("Run source audit and index-hf first")
        candidates = list(session.scalars(select(DemoFile).where(DemoFile.source_id == source.id).order_by(DemoFile.size_bytes)))
        chosen = [d for d in candidates if "-p2.dem" not in d.source_path and "-p1.dem" not in d.source_path][:2]
        if len(chosen) != 2 or sum(d.size_bytes for d in chosen) > report["raw_budget_bytes"]:
            raise ValueError("No two suitable files within pilot budget")
        report["planned_files"] = [{"id": d.id, "bytes": d.size_bytes, "path": d.source_path, "played_at": d.played_at} for d in chosen]
        if not args.execute_archived_smoke:
            print(json.dumps(report, indent=2))
            return
        before = {r.id: sha256(r.artifact) for r in session.scalars(select(ModelRun))}
        metadata_root = Path("data/demo_pipeline/index/blanchon__opencs2_dataset_demo") / chosen[0].revision
        lookup = {}
        for parquet in metadata_root.glob("*.parquet"):
            frame = pd.read_parquet(parquet, columns=["file_name", "rounds_played", "patch_version"])
            lookup.update({r["file_name"]: r for r in frame.to_dict("records")})
        for demo in chosen:
            observed = lookup.get(demo.source_path, {})
            demo.metadata_json = {**demo.metadata_json, "rounds_played": observed.get("rounds_played"), "patch_version": observed.get("patch_version")}
            session.commit()
            print(f"Downloading archived demo {demo.id}: {demo.size_bytes} bytes", flush=True)
            dl = download(session, demo)
            print(f"Parsing demo {demo.id}", flush=True)
            run = parse_demo(session, demo)
            report["files"].append({"id": demo.id, "download": dl, "parser_run": run.id, "parser_status": run.status, "report": run.report, "error": run.error})
            path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
            print(f"Demo {demo.id}: {run.status}; tables={list(run.report['tables'])}", flush=True)
        after = {r.id: sha256(r.artifact) for r in session.scalars(select(ModelRun))}
        report["production_unchanged"] = before == after
        report["coverage"] = coverage_report(session)
        report["finished_at"] = utcnow()
        report["raw_bytes"] = sum(d.size_bytes for d in chosen)
        report["parsed_bytes"] = sum(table["bytes"] for f in report["files"] for table in f["report"]["tables"].values())
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(json.dumps({k:report[k] for k in ["raw_bytes", "parsed_bytes", "production_unchanged"]}), flush=True)
        if not all(f["parser_status"] == "success" for f in report["files"]):
            raise SystemExit(1)


if __name__ == "__main__":
    main()

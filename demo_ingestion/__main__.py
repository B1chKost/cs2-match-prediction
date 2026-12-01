import argparse
import json
from pathlib import Path

from sqlalchemy import select

from .coverage import coverage_report
from .download import download
from .index import index_hf, index_records, register_source, select_files
from .matching import link_demo, sync_match_maps
from .models import DemoFile, demo_database
from .layout import ensure_layout
from .parser import parse_demo  # Register players metadata table before database().


def main(argv=None):
    parser = argparse.ArgumentParser(description="Opt-in demo pipeline; never modifies production models")
    parser.add_argument("--db")
    commands = parser.add_subparsers(dest="command", required=True)
    from .rlin_cli import configure as configure_rlin
    configure_rlin(commands)
    commands.add_parser("init-db")
    index = commands.add_parser("index-hf")
    index.add_argument("repo")
    listing = commands.add_parser("list")
    for arg in ("since", "until", "tournament", "team-id"):
        listing.add_argument(f"--{arg}")
    dl = commands.add_parser("download")
    dl.add_argument("id", type=int)
    dl.add_argument("--max-mib", type=int, default=256)
    dl.add_argument("--allow-archived", action="store_true")
    parse = commands.add_parser("parse")
    parse.add_argument("id", type=int)
    parse.add_argument("--positions-seconds", type=float)
    parse.add_argument("--max-position-rows", type=int, default=100_000)
    parse.add_argument("--grenades", action="store_true")
    commands.add_parser("sync-maps")
    commands.add_parser("coverage")
    link = commands.add_parser("link")
    link.add_argument("demo_id", type=int)
    link.add_argument("map_id", type=int)
    link.add_argument("--evidence", required=True)
    link.add_argument("--reviewer", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'rlin':
            from .rlin_cli import run
            result = run(args)
            print(json.dumps(result, indent=2, default=str))
            return 1 if result.get('event_qc_passed') is False else 0
        ensure_layout()
        with demo_database(args.db)() as session:
            if args.command == "init-db":
                result = {"status": "Demo metadata tables ready"}
            elif args.command == "index-hf":
                result = index_hf(session, args.repo)
            elif args.command == "list":
                result = [{"id": d.id, "path": d.source_path, "played_at": d.played_at, "bytes": d.size_bytes,
                           "tournament": d.tournament, "status": d.status} for d in select_files(session, since=args.since, until=args.until, tournament=args.tournament, team_id=args.team_id)]
            elif args.command == "sync-maps":
                result = sync_match_maps(session)
            elif args.command == "coverage":
                result = coverage_report(session)
            elif args.command == "link":
                item = link_demo(session, args.demo_id, args.map_id, args.evidence, args.reviewer)
                result = {"link_id": item.id, "status": item.status}
            else:
                demo = session.get(DemoFile, args.id)
                if demo is None:
                    raise ValueError("Unknown demo ID")
                if args.command == "download":
                    import pandas as pd
                    if not args.allow_archived and (not demo.played_at or pd.Timestamp(demo.played_at) < pd.Timestamp.now(tz="UTC")-pd.Timedelta(days=180)):
                        raise ValueError("Outside 180 days or unknown date; technical archived test requires --allow-archived")
                    result = download(session, demo, max_bytes=args.max_mib * 1024**2)
                else:
                    run = parse_demo(session, demo, positions_seconds=args.positions_seconds, position_max_rows=args.max_position_rows, grenades=args.grenades)
                    result = {"id": run.id, "status": run.status, "output_path": run.output_path, "report": run.report, "error": run.error}
            print(json.dumps(result, indent=2, default=str))
            return 1 if isinstance(result, dict) and result.get("status") == "failed" else 0
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

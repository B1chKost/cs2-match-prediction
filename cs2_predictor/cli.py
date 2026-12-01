import argparse
import json
import sys

from .db import database
from .demo import generate
from .ingest import import_csv, settle, sync
from .modeling import evaluate_run, latest_run, train
from .service import save_prediction


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local CS2 predictor; demo data is synthetic")
    parser.add_argument("--db", help="SQLite file (default data/cs2.db)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init-db")
    sync_parser = commands.add_parser("sync")
    sync_parser.add_argument("--months", type=int, default=6)
    sync_parser.add_argument("--full", action="store_true", help="Recheck the full history window instead of incremental sync")
    sync_parser.add_argument("--overlap-days", type=int, default=2, help="Recheck recent days for corrections (default 2)")
    importer = commands.add_parser("import-csv")
    importer.add_argument("path")
    importer.add_argument("--demo", action="store_true")
    importer.add_argument("--source", default="csv")
    demo = commands.add_parser("demo")
    demo.add_argument("--path", default="examples/demo.csv")
    for command in ("train", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("--demo", action="store_true")
        if command == "train":
            sub.add_argument("--months", type=int, default=6)
            sub.add_argument("--cutoff", help="Fixed timezone-aware historical cutoff")
            sub.add_argument("--reference-run", help="Prior run ID for reproduction diagnostics")
    commands.add_parser("settle")
    predict = commands.add_parser("predict")
    predict.add_argument("match_id", type=int)
    args = parser.parse_args(argv)
    try:
        with database(args.db)() as session:
            if args.command == "init-db":
                result = {"status": "Database ready"}
            elif args.command == "sync":
                print(f"Python: {sys.executable}\nStarting sync for {args.months} calendar months", file=sys.stderr, flush=True)
                result = sync(session, args.months, full=args.full, overlap_days=args.overlap_days, progress=lambda message: print(message, file=sys.stderr, flush=True))
            elif args.command == "import-csv":
                result = import_csv(session, args.path, args.demo, args.source)
            elif args.command == "demo":
                result = import_csv(session, generate(args.path), demo=True)
            elif args.command == "train":
                result = train(session, args.months, args.demo, cutoff=args.cutoff, reference_run=args.reference_run).report
            elif args.command == "evaluate":
                run = latest_run(session, args.demo)
                if not run:
                    raise ValueError("No model run. Run train first.")
                result = evaluate_run(run)
            elif args.command == "settle":
                settle(session)
                result = {"status": "Predictions updated"}
            else:
                from .db import Match
                match = session.get(Match, args.match_id)
                if not match:
                    raise ValueError("Unknown match ID")
                p = save_prediction(session, match)
                result = {"id": p.id, "probability_a": p.probability_a, "warning": p.warning, "demo": match.demo}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

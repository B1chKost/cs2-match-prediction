"""Refresh the shared workbench fixtures and finished results on Windows."""
import logging
import time
from datetime import datetime, timedelta, timezone

from cs2_predictor.ingest import PandaScore
from scripts.dual_study_watch import Collector, ROOT


class ResultsClient(PandaScore):
    def request(self, path, params=None):
        if path == "csgo/matches/past":
            end = datetime.now(timezone.utc)
            start = end - timedelta(days=7)
            params = {**(params or {}), "filter[status]": "finished",
                      "range[end_at]": f"{start:%Y-%m-%dT%H:%M:%SZ},{end:%Y-%m-%dT%H:%M:%SZ}",
                      "sort": "-end_at"}
        return super().request(path, params)


def main():
    import msvcrt

    root = ROOT / "data/prospective_dual/dual_study_20261117_v1"
    study = ROOT / "reports/dual_study_20261117_v1/frozen"
    with (root / "workbench_refresh.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        collector = Collector(study, root, client=ResultsClient())
        while not (root / "STOP").exists() and datetime.now(timezone.utc) < datetime.fromisoformat(collector.protocol["window"]["end"]):
            try:
                print(collector.tick(), flush=True)
            except RuntimeError:
                logging.exception("Source refresh failed")
                time.sleep(collector.protocol["source_poll_seconds"])
                continue
            time.sleep(collector.protocol["loop_seconds"])


if __name__ == "__main__":
    main()

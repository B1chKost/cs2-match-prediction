"""Drive the frozen collector with strictly advancing observed UTC timestamps."""
import argparse
import time
from pathlib import Path

import pandas as pd

from scripts.vrs_top60_watch import FocusCollector

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'reports/vrs_top60_prospective_20261118_v1/frozen'
JOURNAL = ROOT / 'data/prospective_focus/vrs_top60_20261118_v1'


def advancing_clock(read=lambda: pd.Timestamp.now(tz='UTC'), wait=lambda: time.sleep(.001)):
    last = None

    def now():
        nonlocal last
        current = read()
        while last is not None and current <= last:
            if current < last:
                raise RuntimeError('UTC clock moved backwards')
            wait()
            current = read()
        last = current
        return current

    return now


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    collector = FocusCollector(STUDY, JOURNAL, clock=advancing_clock())
    if args.smoke:
        print(collector.smoke(), flush=True)
        return
    while collector.clock() < pd.Timestamp(collector.protocol['window']['end']):
        if (JOURNAL / 'STOP').exists():
            return
        print(collector.tick(), flush=True)
        time.sleep(collector.protocol['loop_seconds'])


if __name__ == '__main__':
    main()

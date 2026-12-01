"""Bounded read-only prospective collector. No fitting, fetching or promotion.

STOP file terminates at the next wakeup; terminating the recorded PID stops
immediately. The watcher logs and fails on integrity errors, never hides them.
"""
import argparse
import hashlib
from datetime import datetime,timezone
import json
from pathlib import Path
import sqlite3
import time

from .controlled_v3 import collect,load_experiment
from .prospective import ImmutableJournal
from .quality import aware


def verify_runtime(frozen,live):
    for path in Path(frozen).glob('*.py'):
        counterpart=Path(live)/path.name
        if not counterpart.exists() or hashlib.sha256(path.read_bytes()).digest()!=hashlib.sha256(counterpart.read_bytes()).digest():
            raise ValueError(f'Frozen inference runtime code changed: {path.name}; stop collector and version/review explicitly')


def run_loop(step,clock,sleep,until,every,stop_file):
    if every<60:raise ValueError('Polling interval must be at least 60 seconds')
    while clock()<until:
        if Path(stop_file).exists():return 'stopped'
        step()
        remaining=(until-clock()).total_seconds()
        if remaining>0:sleep(min(every,remaining))
    return 'window_complete'


def pending_targets(experiment,db,journal,at):
    experiment,protocol=load_experiment(experiment)
    records=ImmutableJournal(Path(journal)/'predictions')
    with sqlite3.connect(Path(db).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        conn.execute('PRAGMA query_only=ON')
        rows=conn.execute('''SELECT m.source_key,m.start FROM matches m JOIN tournaments t ON t.id=m.tournament_id
            WHERE m.demo=0 AND m.status='not_started' AND m.winner IS NULL AND m.end IS NULL AND t.tier IN ('S','A','B')''').fetchall()
    pending=0
    for key,start in rows:
        if not at<aware(start)<aware(protocol['prospective']['end']):continue
        path=records.path(experiment.name+':'+key)
        if path.exists():records.read(path)
        else:pending+=1
    return pending


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--db',type=Path,required=True)
    parser.add_argument('--journal',type=Path,required=True)
    parser.add_argument('--every',type=int,default=3600)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    experiment,protocol=load_experiment(args.experiment)
    args.journal.mkdir(parents=True,exist_ok=True)
    clock=lambda:datetime.now(timezone.utc)
    def step():
        verify_runtime(experiment/'immutable/code',Path(__file__).parent)
        now=clock()
        count=pending_targets(experiment,args.db,args.journal,now)
        if count:
            report=collect(experiment,args.db,args.journal)
            if report['errors']:raise ValueError(f'Prospective inference rejected {len(report["errors"])} new targets; inspect collection_runs')
        print(json.dumps(dict(at=now.isoformat(),pending_targets=count,status='collected' if count else 'no_new_targets')),flush=True)
    if args.once:step()
    else:print(run_loop(step,clock,time.sleep,aware(protocol['prospective']['end']).to_pydatetime(),args.every,args.journal/'STOP'),flush=True)


if __name__=='__main__':main()

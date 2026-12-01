"""Read-only production inspection. Does not call database() or create tables."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3


def inspect_upcoming(path):
    path=Path(path).resolve()
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as conn:
        conn.row_factory=sqlite3.Row
        conn.execute('PRAGMA query_only=ON')
        conn.execute('BEGIN')
        records=[dict(row) for row in conn.execute('''
            SELECT m.*,a.name AS team_a_name,b.name AS team_b_name,
                   (SELECT count(*) FROM predictions p WHERE p.match_id=m.id) AS predictions_count,
                   (SELECT count(*) FROM odds o WHERE o.match_id=m.id) AS odds_count
            FROM matches m JOIN teams a ON a.id=m.team_a JOIN teams b ON b.id=m.team_b
            WHERE m.status='not_started' AND (m.winner IS NOT NULL OR m.end IS NOT NULL)
            ORDER BY m.id''')]
        for record in records:
            raw=conn.execute('SELECT received_at,payload_hash,payload FROM raw_matches WHERE source_key=? ORDER BY id DESC LIMIT 1',(record['source_key'],)).fetchone()
            if raw:
                payload=json.loads(raw['payload'])
                record['latest_raw']={k:raw[k] for k in ('received_at','payload_hash')}
                record['latest_raw'].update(status=payload.get('status'),winner=payload.get('winner'),winner_id=payload.get('winner_id'),end=payload.get('end_at',payload.get('end')))
        counts=dict(matches=conn.execute('SELECT count(*) FROM matches').fetchone()[0],
                    predictions=conn.execute('SELECT count(*) FROM predictions').fetchone()[0])
    after=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(path=str(path),read_only=True,query_only=True,affected_count=len(records),records=records,
                counts=counts,file_sha256_before=before,file_sha256_after=after,file_unchanged=before==after,
                schema_tables=[row[0] for row in sqlite_tables(path)])


def sqlite_tables(path):
    with sqlite3.connect(Path(path).as_uri()+'?mode=ro',uri=True) as conn:
        return conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--db',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.resolve()==args.db.resolve():
        raise ValueError('Audit output must not overwrite database')
    report=inspect_upcoming(args.db)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as out:
        json.dump(report,out,ensure_ascii=False,indent=2)
    print(f"Affected records: {report['affected_count']}; DB unchanged: {report['file_unchanged']}")


if __name__=='__main__':
    main()

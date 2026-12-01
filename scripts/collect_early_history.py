"""Bounded historical capture to separate staging; never sync production."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import pandas as pd


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,obj):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def capture(client,output,since,until,max_pages=80,max_bytes=64_000_000,sleep=None):
    sleep=sleep or time.sleep
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    since,until=pd.Timestamp(since),pd.Timestamp(until)
    if since.tzinfo is None or until.tzinfo is None or since>=until or max_pages<1 or max_bytes<1:
        raise ValueError('Invalid capture limits')
    protocol=dict(since=since.isoformat(),until=until.isoformat(),max_pages=max_pages,max_bytes=max_bytes,per_page=100,sort='begin_at')
    protocol_path=output/'capture_protocol.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text())!=protocol:
            raise ValueError('Capture protocol differs; use a new output')
    else:save(protocol_path,protocol)
    manifest_path=output/'capture_manifest.json'
    old=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    known={r['file']:r['sha256'] for r in old.get('pages',[])}
    pages,ids=[],set()
    total_bytes,new_requests=0,0
    for page in range(1,max_pages+1):
        file=output/f'pandascore_page_{page:04d}.json'
        if file.exists():
            if file.name in known and digest(file)!=known[file.name]:
                raise ValueError('Cached page checksum mismatch')
            rows=json.loads(file.read_text(encoding='utf-8'))
            cached=True
        else:
            sleep(1.)
            rows=client.request('csgo/matches/past',{'range[begin_at]':f'{since.isoformat()},{until.isoformat()}',
                                                    'sort':'begin_at','page':page,'per_page':100})
            new_requests+=1
            cached=False
            if not isinstance(rows,list):raise ValueError('Expected match list')
            encoded=json.dumps(rows,ensure_ascii=False).encode('utf-8')
            if total_bytes+len(encoded)>max_bytes:raise ValueError('Byte budget exceeded')
            with file.open('xb') as stream:stream.write(encoded)
        if not isinstance(rows,list) or len(rows)>100:raise ValueError('Invalid page shape')
        for row in rows:
            date=pd.Timestamp(row.get('begin_at') or row.get('scheduled_at'))
            if date.tzinfo is None or not since<=date<until:
                raise ValueError('API row outside requested range')
            if row.get('id') is None or row['id'] in ids:raise ValueError('Missing/duplicate source ID')
            ids.add(row['id'])
        total_bytes+=file.stat().st_size
        if total_bytes>max_bytes:raise ValueError('Byte budget exceeded')
        pages.append(dict(file=file.name,rows=len(rows),sha256=digest(file),bytes=file.stat().st_size,cached=cached,
                          observed_at=pd.Timestamp.now(tz='UTC').isoformat()))
        complete=len(rows)<100
        report=dict(complete=complete,rows=len(ids),pages=pages,bytes=total_bytes,new_requests=new_requests,
                    historical_availability_verified=False,scope='results/fixtures only; no games/stats/demos')
        save(manifest_path,report)
        if page%5==0 or complete:
            print(f'PandaScore history: pages={page}, rows={len(ids)}, complete={complete}',flush=True)
        if complete:return report
    raise ValueError('Capture page budget exhausted; partial pages preserved')


def main():
    from cs2_predictor.ingest import PandaScore,import_rows
    from cs2_predictor.db import database
    from cs2_predictor.tiers import tier_summary
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    output=args.output.resolve()
    if not output.is_relative_to(root/'reports'):raise ValueError('Use reports staging')
    output.mkdir(exist_ok=True,parents=True)
    protected=[root/'data/cs2.db',*sorted((root/'artifacts').rglob('*.joblib'))]
    before={str(p):digest(p) for p in protected}
    save(output/'protected_before.json',before)
    report=capture(PandaScore(),output,'2026-01-01T00:00Z','2026-05-12T19:36:16.664493Z')
    reports=[]
    with database(output/'pandascore_early.sqlite')() as session:
        for page in report['pages']:
            rows=json.loads((output/page['file']).read_text(encoding='utf-8'))
            reports.append(import_rows(session,rows,'pandascore',tournament_loader=None))
        from sqlalchemy import text
        counts=[dict(r._mapping) for r in session.execute(text('''SELECT t.tier,count(*) n,
            sum(CASE WHEN m.status='finished' AND m.end IS NOT NULL AND m.winner IN (m.team_a,m.team_b) THEN 1 ELSE 0 END) usable
            FROM matches m LEFT JOIN tournaments t ON t.id=m.tournament_id GROUP BY t.tier'''))]
        ranges=session.execute(text('SELECT min(start),max(start),count(*) FROM matches')).one()
    changed=[p for p,h in before.items() if digest(p)!=h]
    if changed:raise AssertionError('Production changed')
    save(output/'staging_summary.json',dict(captured=report['rows'],complete=report['complete'],normalization=reports,
        tiers=counts,earliest=ranges[0],latest=ranges[1],normalized=ranges[2],classifier_fits=0,
        production_unchanged=True,staging=str(output/'pandascore_early.sqlite'),historical_tier_retrospective=True))
    print(json.dumps(dict(captured=report['rows'],normalized=ranges[2],tiers=counts,production_unchanged=True)),flush=True)


if __name__=='__main__':main()

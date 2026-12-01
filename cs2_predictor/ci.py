"""Stdlib-only change classifier for CI; no ML imports or training."""
import argparse
import json
from pathlib import Path
import subprocess


def classify_changes(paths):
    paths=[p.replace('\\','/').lstrip('./') for p in paths]
    ml=any((p.startswith('cs2_predictor/') and p.endswith('.py') and p not in ('cs2_predictor/ci.py','cs2_predictor/quality.py'))
           or p in ('pyproject.toml','scripts/stabilize_baseline.py','tests/constraints-ci.txt')
           or (p.startswith(('tests/fixtures/','data/')) and p.endswith(('.csv','.parquet','.joblib','protocol.json')))
           for p in paths)
    return dict(fast=True,full=True,ml=ml,dem=any(p.startswith('demo_ingestion/') for p in paths),paths=paths)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base')
    parser.add_argument('--head',default='HEAD')
    parser.add_argument('--paths',nargs='*')
    parser.add_argument('--github-output',type=Path)
    args=parser.parse_args()
    if args.paths is not None:
        result=classify_changes(args.paths)
    elif args.base and set(args.base)!={'0'}:
        run=subprocess.run(['git','diff','--name-only',args.base,args.head],check=True,capture_output=True,text=True)
        result=classify_changes(run.stdout.splitlines())
    else:
        # Missing diff information must never silently bypass the ML gate.
        result=dict(fast=True,full=True,ml=True,dem=True,paths=[],reason='Unknown diff: conservative validation')
    if args.github_output:
        with args.github_output.open('a',encoding='utf-8') as out:
            for key in ('fast','full','ml','dem'):
                out.write(f'{key}={str(result[key]).lower()}\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()

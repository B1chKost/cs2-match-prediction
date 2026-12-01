"""Freeze existing recipes and inputs; no refit and no production mutation."""
from copy import deepcopy
from pathlib import Path
import shutil
import sqlite3

import joblib
import pandas as pd

from scripts.dual_study import study_window
from scripts.map_native_models import METRICS
from scripts.map_source_aggregates import source_adr_observation
from scripts.run_baseline_research import ROOT,sha
from scripts.run_map_native_missing import read,write

STUDY=ROOT/'reports/dual_study_20261117_v1/frozen'


def main():
    STUDY.mkdir(parents=True,exist_ok=False)
    before={str(p):sha(p) for p in [ROOT/'data/cs2.db',*sorted((ROOT/'artifacts').rglob('*.joblib'))]}
    series_dir=ROOT/'reports/series_bo_followup_20261117_v1/run'
    cb_dir=ROOT/'reports/rlin_real_training_20261117_v1/run'
    map_dir=ROOT/'reports/map_early_labels_20261117_v1/run'
    models={'series_bo':series_dir/'fold4_BT_majority_link.joblib',
            'series_cb':cb_dir/'fold4_rlin202_true_end_history.joblib',
            'map_cb':map_dir/'fold3_context_source_adr.joblib'}
    cutoffs={}
    for name,path in models.items():
        shutil.copy2(path,STUDY/(name+'.joblib'))
        model=joblib.load(path);cutoffs[name]=getattr(model,'cutoff_',getattr(model,'fit_cutoff_',None))
    with sqlite3.connect((ROOT/'data/cs2.db').resolve().as_uri()+'?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row;db.execute('PRAGMA query_only=ON')
        teams=[dict(r) for r in db.execute('SELECT id,source_key,name FROM teams')]
        local=[dict(r) for r in db.execute('''SELECT m.id,m.source_key,m.team_a,m.team_b,m.winner,m.start,m.end,m.status,m.best_of,t.tier
            FROM matches m JOIN tournaments t ON t.id=m.tournament_id WHERE m.demo=0 AND m.status='finished'
            AND m.source_key LIKE 'pandascore:%' AND m.winner IN(m.team_a,m.team_b) AND m.start<m.end
            AND t.tier IN('S','A','B','C','D') AND m.best_of IN(1,3,5)''')]
    audit=read(cb_dir/'source_audit.json');early=audit['early']
    subset={r['pandascore'] for r in read(ROOT/'reports/data_expansion_20261117_v1/data_audit.json')['rlin_prior_warmup']['agreeing']}
    bundle=read(ROOT/'reports/map_result_v1/unified/bundle.json')
    previous=read(map_dir/'history.json')
    maps={r['id']:deepcopy(r) for r in [*bundle['history'],*previous] if r.get('source_kind')=='rlin_map'}
    qc={r['map_id']:r for r in bundle['qc_assessments']}
    metadata={}
    for relative in ('reports/rlin_180/staging.sqlite','reports/baseline_next_20261117_v1/archive/staging.sqlite',
                     'reports/rlin_real_training_20261117_v1/rlin_new_sample/staging.sqlite','reports/map_early_labels_20261117_v1/capture/staging.sqlite'):
        with sqlite3.connect((ROOT/relative).resolve().as_uri()+'?mode=ro',uri=True) as db:
            import json
            metadata.update({key:json.loads(body) for key,body in db.execute('SELECT id,body FROM source_maps')})
    now=pd.Timestamp.now(tz='UTC').isoformat()
    local=[r for r in local if pd.Timestamp(r['end'])<pd.Timestamp(now)]
    for r in maps.values():
        if 'aggregate_groups' not in r:
            q=qc[r['id']]
            r['aggregate_groups']={name:q['round_stats']['passed'] if name in METRICS[:4] else q['full_event']['passed'] for name in METRICS}
        r['source_adr']=source_adr_observation(r,metadata[r['id']])
        r['available_at']=now
    canonical={key:v['canonical'] for key,v in bundle['teams'].items() if v.get('canonical') and not v.get('conflict')}
    write(STUDY/'inputs.json',dict(local=local,early=early,cb_early=[r for r in early if r['source_key'] in subset],
        teams=teams,canonical_teams=canonical,map_records=list(maps.values()),available_at=now))
    runtime=[*sorted((ROOT/'cs2_predictor').glob('*.py')),*[ROOT/'scripts'/name for name in
        ('dual_study.py','dual_study_watch.py','native_baseline_models.py','series_bo_models.py','map_native_models.py','map_source_aggregates.py')]]
    protocol=dict(schema='dual-prospective-v1',frozen_at=now,window=study_window(now),
        recipes=dict(series='half frozen seriesCB plus half smooth BO strength',maps='half sourceADR CB plus half BO1 latent strength'),
        model_source_cutoffs=cutoffs,new_fits=0,model_age_explicit=True,
        market_access='unavailable_public_sample_only',market_missing_is_not_probability_zero=True,
        map_scope='conditional probabilities for training-supported map names, pre-series; no claimed confirmed veto',
        roster_veto_features='not added to frozen recipes; future context collection requires observed timestamps',
        source_poll_seconds=900,loop_seconds=60,max_source_requests=12000,max_storage_bytes=2000000000,
        publishable=False,independent_results_pending=True)
    write(STUDY/'protocol.json',protocol)
    write(STUDY/'protected_asset_hashes.json',before)
    write(STUDY/'runtime_hashes.json',{str(p):sha(p) for p in runtime})
    write(STUDY/'artifact_hashes.json',{p.name:sha(p) for p in STUDY.iterdir() if p.is_file()})
    assert all(sha(p)==h for p,h in before.items())
    print('Frozen study:',STUDY,'window:',protocol['window'],flush=True)


if __name__=='__main__':main()

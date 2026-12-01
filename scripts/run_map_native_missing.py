"""Fixed map-label experiment on exposed development, no production writes."""
from collections import Counter
from copy import deepcopy
import argparse
import json
import math
from pathlib import Path
import sqlite3

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.experiment_stats import paired_block_intervals
from cs2_predictor.maps import combined_features, instant
from cs2_predictor.map_qc import assess_map, research_availability
from cs2_predictor.map_data import result_record
from cs2_predictor.map_training import SymmetricMapModel
from demo_ingestion.rlin import decode_payload
from scripts.baseline_research_models import FitBudget
from scripts.map_native_models import METRICS, NativeMapCatBoost, MapTeamModel, partial_map_features, swap_maps
from scripts.run_baseline_research import ROOT, sha, scalar_metrics

OUT = ROOT / 'reports/map_native_missing_20261117_v1'
BASE = ROOT / 'reports/map_result_v1/unified'
WF = ROOT / 'reports/map_walkforward_v1/run'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and math.isnan(value):return None
    return value


def write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(clean(value),stream,ensure_ascii=False,indent=2,allow_nan=False)


def early_history(bundle):
    audit = read(ROOT / 'reports/rlin_real_training_20261117_v1/run/source_audit.json')
    mapping = bundle['teams']
    history = []
    for r in audit['early']:
        a,b = [mapping.get(r[k],{}).get('canonical') or r[k] for k in ('a_key','b_key')]
        history.append(dict(id=r['source_key'],series_id=r['source_key'],source_kind='pandascore',
            team_a=a,team_b=b,team_a_win=int(r['winner']==r['team_a']),map_name=None,
            start=r['start'],ended_at=r['end'],available_at=r['end'],
            historical_availability_verified=False,availability_mode='historical-backtest'))
    end_by_rlin = {r['rlin_id']:r['end'] for r in audit['qualified_rlin']['links']}
    extra_maps, rejected = [], []
    for folder,result in [
        (ROOT / 'reports/baseline_next_20261117_v1/archive','results.json'),
        (ROOT / 'reports/rlin_real_training_20261117_v1/rlin_new_sample','../rlin_new_results.json')]:
        samples = read(folder / result)['samples']
        with sqlite3.connect((folder/'staging.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
            for sample in samples:
                key = sample.get('id') or sample['map_id']
                m = json.loads(db.execute('SELECT body FROM source_maps WHERE id=?',(key,)).fetchone()[0])
                s = json.loads(db.execute('SELECT body FROM source_series WHERE id=?',(m['series_id'],)).fetchone()[0])
                b = json.loads(db.execute('SELECT body FROM blobs WHERE id=?',(key,)).fetchone()[0])
                assert sha(b['path']) == b['sha256']
                payload = decode_payload(Path(b['path']).read_bytes())
                q = assess_map(s,m,payload,dict(event_qc_passed=False,qc_errors=['full_event_failed']))
                if not q['map_result']['passed']:
                    rejected.append(dict(id=key,reasons=q['map_result']['reasons']));continue
                row = result_record(s,m,payload,q,b,{})
                row = research_availability(row,payload,end_by_rlin.get(str(s['id'])))
                row['aggregate_groups'] = {name:False for name in METRICS}
                assert not row['aggregates']
                extra_maps.append(row)
    return [*history,*extra_maps],dict(panda_rows=len(history),map_rows=len(extra_maps),rejected_maps=rejected,
                                     event_features_from_new_replays=0,retrospective=True)


def prepare(output):
    data = read(BASE/'bundle.json')
    folds = read(WF/'report.json')['folds']
    exclusion = instant(folds[-1]['end'])
    rows = [r for r in read(BASE/'dataset.json') if instant(r['start']) < exclusion]
    qc = {r['map_id']:r for r in data['qc_assessments']}
    history = []
    for original in data['history']:
        if not original.get('available_at') or instant(original['available_at']) >= exclusion:continue
        r = deepcopy(original)
        if r.get('source_kind') == 'rlin_map':
            q = qc[r['id']]
            r['aggregate_groups'] = {name:q['round_stats']['passed'] if name in METRICS[:4] else q['full_event']['passed'] for name in METRICS}
        history.append(r)
    early,info = early_history(data)
    assert not {h['id'] for h in history} & {h['id'] for h in early}
    warm_history = [*early,*history]
    base,context,warm = [],[],[]
    for i,r in enumerate(rows):
        base.append({**r,'schema':'premap-native-missing-v1','features':dict(r['features'])})
        context.append({**base[-1],'features':{**r['features'],**partial_map_features(r,history)}})
        warm.append({**base[-1],'features':{**combined_features(r,warm_history),**partial_map_features(r,warm_history)}})
        if (i+1)%200==0:print(f'Prepared map features {i+1}/{len(rows)}',flush=True)
    for name,ds in [('base',base),('context',context),('early',warm)]:write(output/(name+'_dataset.json'),ds)
    write(output/'early_history_audit.json',info)
    write(output/'feature_history.json',history)
    write(output/'warm_feature_history.json',warm_history)
    return base,context,warm,folds


def run(output):
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):raise ValueError('Use reports staging')
    output.mkdir(parents=True,exist_ok=False)
    protected = [ROOT/'data/cs2.db',*sorted((ROOT/'artifacts').rglob('*.joblib')),
        *sorted(BASE.glob('*.joblib')),*sorted((ROOT/'cs2_predictor').glob('*.py')),
        BASE/'bundle.json',BASE/'dataset.json',WF/'validation_predictions.json',
        ROOT/'scripts/map_native_models.py',Path(__file__),OUT/'protocol.json']
    before = {str(p):sha(p) for p in protected}
    write(output/'protected_before.json',before);write(output/'protocol.json',read(OUT/'protocol.json'))
    base,context,warm,folds = prepare(output)
    frames = {name:{r['id']:r for r in rows} for name,rows in [('base',base),('context',context),('early',warm)]}
    ledger = FitBudget(output/'fit_ledger',24)
    old = pd.DataFrame(read(WF/'validation_predictions.json'))
    predictions,metrics,checks = [],[],[]
    for fold,info in enumerate(folds):
        forecasts = dict(constant_05=np.full(len(info['validation_ids']),.5))
        validation = [frames['base'][key] for key in info['validation_ids']]
        y = np.array([r['team_a_win'] for r in validation])
        for kind in ('A','C'):
            prior = old[(old.fold==fold)&(old.model==kind)].set_index('map_id').loc[info['validation_ids']]
            np.testing.assert_array_equal(prior.y,y)
            forecasts['old_'+kind] = prior.p.to_numpy()
        for name in ('C_zero_control','C_native_signed','C_native_context','C_native_context_early','map_BT_global','map_BT_hierarchical'):
            frame = frames['early' if name.endswith('_early') else 'context' if name=='C_native_context' else 'base']
            tr,va = ([frame[key] for key in info[field]] for field in ('train_ids','validation_ids'))
            assert not {r['series_id'] for r in tr}&{r['series_id'] for r in va}
            assert all(instant(r['available_at'])<instant(info['start']) and instant(r['ended_at'])<instant(info['start']) for r in tr)
            ledger.claim(f'map_{fold}_{name}')
            if name=='C_zero_control':
                model = SymmetricMapModel('catboost','C').fit(tr)
                model.target_unit_='map';model.fit_cutoff_=info['start']
            elif name.startswith('map_BT'):
                model = MapTeamModel(.5 if name.endswith('hierarchical') else 0.).fit(tr,info['start'])
            else:
                model = NativeMapCatBoost('signed' if name=='C_native_signed' else 'context').fit(tr,info['start'])
            p = model.predict(va)
            path = output/f'fold{fold}_{name}.joblib';joblib.dump(model,path)
            np.testing.assert_array_equal(p,joblib.load(path).predict(va))
            np.testing.assert_allclose(p+model.predict(swap_maps(va)),1,atol=1e-12,rtol=0)
            if name=='C_zero_control':np.testing.assert_allclose(p,forecasts['old_C'],atol=2e-15,rtol=0)
            forecasts[name]=p
            checks.append(dict(fold=fold,model=name,train_rows=len(tr),validation_rows=len(va),
                train_ids=info['train_ids'],validation_ids=info['validation_ids'],cutoff=info['start'],
                target='map',reload_exact=True,swap=True))
        for name in ('C_native_signed','C_native_context','C_native_context_early'):
            forecasts[name+'/half_mapBT']=(forecasts[name]+forecasts['map_BT_global'])/2
        for name,p in forecasts.items():
            metrics.append(dict(fold=fold,model=name,**scalar_metrics(y,p)))
            predictions.extend(dict(fold=fold,map_id=r['id'],series_id=r['series_id'],start=r['start'],
                                    y=int(label),p=float(prob),model=name) for r,label,prob in zip(validation,y,p))
        pd.DataFrame(metrics).to_csv(output/'fold_metrics.csv',index=False)
        print(f'Map fold {fold+1}/4 complete; train={len(tr)}, validation={len(va)}',flush=True)
    predictions = pd.DataFrame(predictions)
    predictions.to_csv(output/'predictions.csv',index=False,float_format='%.17g')
    pooled = [dict(model=name,**scalar_metrics(g.y,g.p)) for name,g in predictions.groupby('model',sort=False)]
    pd.DataFrame(pooled).to_csv(output/'pooled_metrics.csv',index=False)
    intervals = {}
    for name,g in predictions.groupby('model',sort=False):
        if name in ('old_A','old_C','constant_05'):continue
        intervals[name] = {}
        for reference in ('old_A','old_C','constant_05'):
            ref=predictions[predictions.model==reference].set_index('map_id').loc[g.map_id]
            intervals[name][reference]=paired_block_intervals(g.y,g.p,ref.p,g.series_id,repeats=2000,seed=42)
    write(output/'paired_series_intervals.json',intervals)
    write(output/'domain_checks.json',checks)
    assert all(sha(p)==h for p,h in before.items())
    write(output/'completion.json',dict(status='complete',target='map',fits=24,
        validation_maps=predictions.map_id.nunique(),validation_series=predictions.series_id.nunique(),
        production_unchanged=True,old_test_scored=False,publishable=False))
    print(pd.DataFrame(pooled).sort_values('log_loss').to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)

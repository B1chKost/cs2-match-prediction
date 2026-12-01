"""Bounded temporal research using existing local data; never production writes.

python -m scripts.run_baseline_research --output reports/<new-run>
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sqlite3
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.experiment_stats import score_summary, paired_block_intervals
from cs2_predictor.features import build_features
from cs2_predictor.symmetric import RAW_COLUMNS, swap_frame
from scripts.baseline_research_models import (SCHEMA, ResearchClassifier, temporal_split,
        apply_policy, elo_prior, FitBudget, fit_temperature, temperature)

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'reports/baseline_research_20261117_v1/protocol.json'
FROZEN=ROOT/'artifacts/challengers/baseline_v3_controlled_20261115/immutable/dataset.csv'
POLICIES=('raw','historical','smooth')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    with Path(path).open('x',encoding='utf-8') as out:
        json.dump(value,out,ensure_ascii=False,indent=2,allow_nan=False,
                  default=lambda v:v.item() if isinstance(v,np.generic) else str(v))


def specs_from_protocol(protocol):
    result=[]
    for row in protocol['candidates']:
        name=row['name']
        if name=='elo_slope':
            spec=dict(name=name,family='elo')
        elif name=='v3_lr_control':
            spec=dict(name=name,family='v3')
        elif name.startswith('cb_'):
            spec=dict(name=name,family='catboost',variant='context',depth=row['depth'],iterations=row['iterations'],decay=name.endswith('decay90'))
        else:
            variant={'lr_minimal':'minimal','lr_shared_bo':'shared_bo','lr_reliability':'reliability'}.get(name,'base')
            spec=dict(name=name,family='logistic',variant=variant,C=row['C'],decay=name.endswith('decay90'))
        result.append(spec)
    return result


def datasets(db,cutoff):
    frozen=pd.read_csv(FROZEN,float_precision='round_trip')
    # The old test is removed before any label-dependent operation.
    at=pd.to_datetime(frozen.start,utc=True,format='ISO8601')
    ended=pd.to_datetime(frozen.end,utc=True,format='ISO8601')
    frozen=frozen[(at<pd.Timestamp(cutoff))&(ended<pd.Timestamp(cutoff))].copy()
    with sqlite3.connect(Path(db).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        conn.execute('PRAGMA query_only=ON')
        conn.row_factory=sqlite3.Row
        records=[dict(r) for r in conn.execute('''SELECT m.id,m.source_key,m.start,m.end,m.status,m.winner,m.team_a,m.team_b,m.best_of,t.tier
            FROM matches m JOIN tournaments t ON t.id=m.tournament_id
            WHERE m.demo=0 AND m.source_key LIKE 'pandascore:%' AND m.status='finished'
            AND m.end<? AND m.winner IN (m.team_a,m.team_b) AND m.start<m.end AND t.tier IN ('S','A','B','C','D')''',(pd.Timestamp(cutoff).isoformat(),))]
    objects=[SimpleNamespace(**r) for r in records]
    all_frame=build_features(objects)
    all_frame=all_frame[pd.to_datetime(all_frame.start,utc=True,format='ISO8601')>=pd.Timestamp('2026-05-12T19:36:16.664493Z')].copy()
    indexed=all_frame.set_index('id',drop=False)
    expanded=indexed.loc[frozen.id].reset_index(drop=True)
    for c in ('id','start','end','y'):
        if not frozen[c].reset_index(drop=True).equals(expanded[c]):
            raise ValueError(f'Frozen/current source conflict in {c}; do not silently mix datasets')
    tiers={r['id']:r['tier'] for r in records}
    all_frame['tier']=[tiers[i] for i in all_frame.id]
    return dict(frozen_SAB=(frozen,frozen.copy()),
                all_tier_history_SAB_labels=(expanded,expanded.copy()),
                all_tier_history_all_tier_labels=(all_frame,expanded.copy())),records


def scalar_metrics(y,p):
    score=score_summary(y,p)
    return {k:score[k] for k in ('n','log_loss','brier','accuracy','roc_auc','ece')}


def validate_model(model,frame,path):
    p=model.predict_proba(frame)[:,1]
    joblib.dump(model,path)
    np.testing.assert_array_equal(p,joblib.load(path).predict_proba(frame)[:,1])
    residual=0.
    for bo in (1,3,5,np.nan):
        probe=frame.assign(best_of=bo)
        pp=model.predict_proba(probe)[:,1]
        qq=model.predict_proba(swap_frame(probe,legacy_elo_sentinel=False))[:,1]
        residual=max(residual,float(np.abs(pp+qq-1).max()))
    if residual>1e-12:
        raise AssertionError('Research model swap regression')
    probe=frame.iloc[:3].copy()
    probe[RAW_COLUMNS]=np.nan
    probe['history_count']=0
    np.testing.assert_allclose(model.predict_proba(probe)[:,1],.5,atol=1e-12)
    reordered=frame[frame.columns[::-1]]
    np.testing.assert_array_equal(p,model.predict_proba(reordered)[:,1])
    return dict(swap_max=residual,serialization_exact=True,cold_neutral=True,schema_order=True)


def run(output,db):
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):
        raise ValueError('Output must be a new reports directory')
    output.mkdir(parents=True,exist_ok=False)
    protocol=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    write(output/'protocol.json',protocol)
    write(output/'runtime.json',dict(python=platform.python_version(),libraries={k:version(k) for k in ('numpy','pandas','scikit-learn','scipy','catboost','joblib')},
                                  code={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'scripts/baseline_research_models.py']},protocol_sha256=sha(PROTOCOL)))
    protected=[Path(db),*sorted((ROOT/'artifacts').rglob('*.joblib')),*sorted((ROOT/'cs2_predictor').glob('*.py')),FROZEN,PROTOCOL]
    before={str(p.resolve()):sha(p) for p in protected}
    write(output/'protected_before.json',before)
    data,records=datasets(db,protocol['fold_boundaries'][-1])
    write(output/'local_source_snapshot.json',records)
    write(output/'source_manifest.json',dict(source_rows=len(records),source_sha256=sha(output/'local_source_snapshot.json'),
                versions={name:dict(train_population=len(train),target_population=len(targets)) for name,(train,targets) in data.items()},
                historical_availability_verified=False,current_tier_retrospective=True,old_test_excluded=True))
    for name,(frame,targets) in data.items():
        frame.to_csv(output/(name+'.csv'),index=False,float_format='%.17g')
        targets.to_csv(output/(name+'_targets.csv'),index=False,float_format='%.17g')
    specs=specs_from_protocol(protocol)
    budget=FitBudget(output/'fit_ledger',protocol['fit_budget']['candidate_fits']+protocol['fit_budget']['selected_temperature_fits'])
    metrics,predictions,selected_rows,checks=[],[],[],[]
    baseline_targets={}
    for regime,(population,targets) in data.items():
        for fold,(start,end) in enumerate(zip(protocol['fold_boundaries'],protocol['fold_boundaries'][1:]),1):
            past,_=temporal_split(population,start,end)
            _,validation=temporal_split(targets,start,end)
            inner_start=pd.Timestamp(start)-pd.Timedelta(days=14)
            inner_train,_=temporal_split(past,inner_start,start)
            _,inner_val=temporal_split(targets,inner_start,start)
            if min(len(inner_train),len(inner_val),len(validation))<10:
                raise ValueError('Predeclared split has insufficient support')
            if set(past.id)&set(validation.id) or set(inner_train.id)&set(inner_val.id):
                raise AssertionError('Temporal ID overlap')
            ids=validation.id.tolist()
            if fold not in baseline_targets:
                baseline_targets[fold]=ids
            elif baseline_targets[fold]!=ids:
                raise AssertionError('Target IDs/order differ by data regime')
            folder=output/f'{regime}_fold{fold}'
            folder.mkdir()
            inner_options={'constant':np.full(len(inner_val),.5),'elo':elo_prior(inner_val)}
            outer_options={'constant':np.full(len(validation),.5),'elo':elo_prior(validation)}
            for spec in specs:
                name=spec['name']
                budget.claim(f'{regime}_fold{fold}_{name}_inner')
                inner_model=ResearchClassifier(spec).fit(inner_train,inner_train.y.astype(int),inner_start)
                inner_p=inner_model.predict_proba(inner_val)[:,1]
                budget.claim(f'{regime}_fold{fold}_{name}_outer')
                model=ResearchClassifier(spec).fit(past,past.y.astype(int),start)
                check=validate_model(model,validation,folder/(name+'.joblib'))
                checks.append(dict(regime=regime,fold=fold,model=name,**check))
                p=model.predict_proba(validation)[:,1]
                for policy in POLICIES:
                    key=name+'/'+policy
                    inner_options[key]=apply_policy(inner_p,inner_val,policy)
                    outer_options[key]=apply_policy(p,validation,policy)
            scores={key:float(scalar_metrics(inner_val.y,p)['log_loss']) for key,p in inner_options.items()}
            winner=min(scores,key=lambda k:(scores[k],k))
            budget.claim(f'{regime}_fold{fold}_selected_temperature')
            slope=fit_temperature(inner_val.y,inner_options[winner])
            outer_options['nested_selected']=outer_options[winner]
            outer_options['nested_selected_half']=.5+(outer_options[winner]-.5)*.5
            outer_options['nested_selected_temperature']=temperature(outer_options[winner],slope)
            selected_rows.append(dict(regime=regime,fold=fold,train_rows=len(past),inner_train_rows=len(inner_train),
                    inner_validation_rows=len(inner_val),outer_validation_rows=len(validation),selected=winner,
                    inner_ll=scores[winner],slope=slope,start=start,end=end,
                    outer_ll=scalar_metrics(validation.y,outer_options['nested_selected'])['log_loss']))
            write(folder/'selection.json',dict(selected=winner,slope=slope,inner_scores=scores,inner_train_ids=inner_train.id.tolist(),
                                               inner_validation_ids=inner_val.id.tolist(),outer_train_ids=past.id.tolist(),validation_ids=ids))
            for name,p in outer_options.items():
                score=scalar_metrics(validation.y,p)
                metrics.append(dict(regime=regime,fold=fold,model=name,**score))
                predictions.extend(dict(regime=regime,fold=fold,model=name,id=int(i),start=s,y=int(y),best_of=float(bo),history_count=int(n),p=float(prob))
                    for i,s,y,bo,n,prob in zip(validation.id,validation.start,validation.y,validation.best_of,validation.history_count,p))
            pd.DataFrame(metrics).to_csv(output/'fold_metrics.csv',index=False)
            pd.DataFrame(selected_rows).to_csv(output/'nested_selection.csv',index=False)
            print(f'{regime} fold{fold}: train={len(past)} validation={len(validation)} selected={winner} LL={selected_rows[-1]["outer_ll"]:.6f}',flush=True)
    predictions=pd.DataFrame(predictions)
    predictions.to_csv(output/'validation_predictions.csv',index=False,float_format='%.17g')
    pooled=[]
    for (regime,name),group in predictions.groupby(['regime','model'],sort=False):
        pooled.append(dict(regime=regime,model=name,**scalar_metrics(group.y,group.p)))
    pooled=pd.DataFrame(pooled)
    pooled.to_csv(output/'pooled_metrics.csv',index=False)
    pd.DataFrame(checks).to_csv(output/'domain_checks.csv',index=False)
    intervals={}
    for regime,group in predictions.groupby('regime'):
        intervals[regime]={}
        reference=group[group.model=='elo'].set_index('id')
        for name in ('nested_selected','nested_selected_half','nested_selected_temperature'):
            selected=group[group.model==name].set_index('id').loc[reference.index]
            intervals[regime][name]=paired_block_intervals(selected.y,selected.p,reference.p,selected.start.str[:10],repeats=2000,seed=42)
    write(output/'paired_intervals.json',intervals)
    after={str(p.resolve()):sha(p) for p in protected}
    if before!=after:
        raise AssertionError('Protected data/models/runtime changed')
    write(output/'integrity.json',dict(unchanged=True,files=after))
    write(output/'completion.json',dict(status='complete',schema=SCHEMA,candidate_fits=288,temperature_fits=12,
                actual_fit_claims=len(list((output/'fit_ledger').glob('*.json'))),old_test_evaluated=False,publishable=False,
                publication_blockers=['Exposed development windows, no independent future outcomes','Research models not activated in production']))
    print(pooled[pooled.model.isin(['elo','constant','nested_selected','nested_selected_half','nested_selected_temperature'])].to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--db',type=Path,default=ROOT/'data/cs2.db')
    args=parser.parse_args()
    run(args.output,args.db)


if __name__=='__main__':
    main()

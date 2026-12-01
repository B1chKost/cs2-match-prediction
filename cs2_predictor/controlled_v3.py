"""One locked v3 experiment and separately stored prospective predictions.

No network, production registration, migrations or writes to source SQLite.
Phases are explicit: prepare -> fit -> analyze -> collect. Fit claims cannot
be retried silently. Historical holdouts are development diagnostics only.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import sqlite3
from xml.etree import ElementTree

import joblib
import numpy as np
import pandas as pd
from .artifacts import save_inference
from .experiment_stats import score_summary,paired_block_intervals
from .features import baseline
from .ml_validation import original_probability
from .modeling import predict_frame
from .prospective import ImmutableJournal,canonical,write_prediction_once
from .prospective_data import capture_current,frame_at
from .quality import audit_temporal_partition,aware
from .symmetric import RAW_COLUMNS,swap_frame,probability_one
from .symmetric_v3 import V3_SCHEMA,SymmetricBaselineClassifierV3,SymmetricFeaturesV3

ROOT=Path(__file__).resolve().parents[1]
FIX=ROOT/'tests/fixtures/continuous'


def safe(value):
    if isinstance(value,dict):return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [safe(v) for v in value]
    if isinstance(value,np.generic):return safe(value.item())
    if isinstance(value,pd.Timestamp):return value.isoformat()
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,payload):
    with Path(path).open('x',encoding='utf-8') as out:
        json.dump(safe(payload),out,ensure_ascii=False,indent=2,allow_nan=False)


class FitLedger:
    def __init__(self,root,allow_refit=False):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.allow_refit=allow_refit

    def claim(self,stage,kind,rows):
        expected={'evaluation':521}
        if self.allow_refit:expected['refit']=793
        if kind not in ('logistic','catboost') or stage not in expected or rows!=expected[stage]:
            raise ValueError('Fit outside the frozen budget')
        write_json(self.root/f'{stage}_{kind}.json',dict(stage=stage,kind=kind,rows=rows,
                   started_at=pd.Timestamp.now(tz='UTC'),fit_count=1))


def partition(frame,protocol):
    start,end=(pd.to_datetime(frame[c],utc=True,format='ISO8601') for c in ('start','end'))
    vb,tb,cut=map(pd.Timestamp,(protocol['train_end_exclusive'],protocol['validation_end_exclusive'],protocol['old_test_end_exclusive']))
    parts=dict(train=frame[(start<vb)&(end<vb)],validation=frame[(start>=vb)&(end<tb)],test=frame[(start>=tb)&(end<cut)])
    if [len(v) for v in parts.values()]!=[521,142,129]:raise ValueError('Unexpected frozen split sizes')
    if audit_temporal_partition(parts['train'],parts['validation'],parts['test'],vb,tb,cut):raise ValueError('Temporal split violation')
    return parts


def verify_gates():
    latest=max(p.stat().st_mtime for p in list((ROOT/'cs2_predictor').glob('*.py'))+list((ROOT/'tests').glob('*.py')))
    for name in ('pre_fit_fast','pre_fit_full'):
        path=ROOT/f'reports/baseline_v3/{name}.xml'
        tree=ElementTree.parse(path)
        for suite in tree.iter('testsuite'):
            if int(suite.get('failures',0)) or int(suite.get('errors',0)):raise ValueError('Required gate failed')
        for case in tree.iter('testcase'):
            skipped=case.find('skipped')
            if skipped is not None and (skipped.get('type')!='pytest.xfail' or not case.get('name','').startswith(('test_raw_legacy_swap','test_legacy_missing_indicators'))):
                raise ValueError('Unexpected skipped/xfail test')
        if path.stat().st_mtime<latest:raise ValueError('Required gate predates latest code; rerun it')


def fingerprint(db):
    paths=[Path(db).resolve()]+list((ROOT/'artifacts').rglob('*.joblib'))
    return {str(p):sha(p) for p in paths}


def metadata_from_database(db,frame):
    with sqlite3.connect(Path(db).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        conn.row_factory=sqlite3.Row
        conn.execute('PRAGMA query_only=ON')
        rows={r['id']:dict(r) for r in conn.execute('''SELECT m.id,m.source_key,m.start,m.end,m.winner,m.team_a,m.team_b,
            m.tournament_id,t.source_key AS tournament_source_key,t.name AS tournament_name,t.tier
            FROM matches m LEFT JOIN tournaments t ON t.id=m.tournament_id''')}
    result=[]
    for row in frame.to_dict('records'):
        m=rows[row['id']]
        if row['start']!=m['start'] or row['end']!=m['end'] or int(row['y'])!=int(m['winner']==m['team_a']):
            raise ValueError('Frozen feature/label IDs differ from current normalized metadata')
        result.append(m)
    return pd.DataFrame(result)


def prepare(experiment,db,allow_refit=False):
    verify_gates()
    for name,digest in json.loads((FIX/'sha256.json').read_text()).items():
        if sha(FIX/name)!=digest:raise ValueError('Frozen fixture checksum mismatch')
    experiment=Path(experiment).resolve()
    experiment.mkdir(parents=True,exist_ok=False)
    immutable=experiment/'immutable'
    (immutable/'code').mkdir(parents=True)
    shutil.copy2(FIX/'history.csv',immutable/'dataset.csv')
    for stage in ('evaluation','refit'):
        (immutable/stage).mkdir()
        for kind in ('logistic','catboost'):shutil.copy2(FIX/stage/f'{kind}.joblib',immutable/stage/f'{kind}.joblib')
    for source in (ROOT/'cs2_predictor').glob('*.py'):shutil.copy2(source,immutable/'code'/source.name)
    frame=pd.read_csv(immutable/'dataset.csv',float_precision='round_trip')
    if frame[RAW_COLUMNS].eq(-999).any().any():raise ValueError('Declare a legacy adapter before fitting sentinel-coded data')
    metadata_from_database(db,frame).to_csv(immutable/'metadata.csv',index=False)
    old=json.loads((FIX/'protocol.json').read_text())
    now=pd.Timestamp.now(tz='UTC')
    future=max(pd.Timestamp('2026-11-16T00:00:00Z'),(now+pd.Timedelta(days=1)).ceil('D'))
    protocol=dict(experiment=experiment.name,role='challenger',schema=V3_SCHEMA,frozen_at=now,
        dataset_version='baseline-audit-2026-11-14-v1',dataset_sha256=sha(immutable/'dataset.csv'),
        window_start=old['window_start'],train_end_exclusive=old['train_end_exclusive'],
        validation_end_exclusive=old['validation_end_exclusive'],old_test_end_exclusive=old['old_test_end_exclusive'],
        holdouts='EXPOSED DEVELOPMENT EVALUATION, not independent evidence',sizes=dict(train=521,validation=142,test=129,refit=793),
        allow_refit=allow_refit,fit_budget=4 if allow_refit else 2,
        hyperparameters=dict(logistic=dict(C=.1,max_iter=1000,random_state=42,fit_intercept=False),
            catboost=dict(iterations=200,depth=4,learning_rate=.04,random_seed=42,thread_count=2)),
        augmentation='Original+swap, complemented labels, half weight per orientation',
        preprocessing='native NaN; pooled train-only medians; fixed signed indicators; no H2H; 52 odd features with BO interactions',
        calibration='10 fixed equal-width bins; no fitted recalibration',
        bootstrap=dict(repeats=2000,seed=42,method='paired UTC start-date blocks; 95% percentile; >=5 blocks'),
        refit_policy='Diagnostic only; no refit model selection or prospective substitution',
        prospective=dict(start=future,end=future+pd.Timedelta(days=30),result_cutoff=future+pd.Timedelta(days=31),
            minimum_n=100,primary_stage='evaluation',prediction_policy='first sealed forecast per match and bundle; no recomputation',
            source_policy='read-only local capture; current tiers observed NOW outside production; unknown historical availability not backfilled'),
        libraries={p:version(p) for p in ('numpy','pandas','scikit-learn','catboost','joblib')},python=platform.python_version(),
        source_database=str(Path(db).resolve()),production_mutation=False,event_features=False,parameter_search=False,automatic_promotion=False)
    partition(frame,protocol)
    manifest={str(p.relative_to(immutable)):sha(p) for p in immutable.rglob('*') if p.is_file()}
    protocol['immutable_manifest_sha256']=hashlib.sha256(canonical(manifest)).hexdigest()
    write_json(experiment/'protocol.json',protocol)
    (experiment/'protocol.sha256').write_text(sha(experiment/'protocol.json'))
    write_json(experiment/'immutable_manifest.json',manifest)
    write_json(experiment/'protected_before.json',fingerprint(db))
    for name in ('pre_fit_fast','pre_fit_full'):shutil.copy2(ROOT/f'reports/baseline_v3/{name}.xml',experiment/f'{name}.xml')
    print(f'Frozen {experiment}; fit budget={protocol["fit_budget"]}; independent test {future.isoformat()} onward')


def load_experiment(experiment):
    experiment=Path(experiment).resolve()
    if sha(experiment/'protocol.json')!=(experiment/'protocol.sha256').read_text():raise ValueError('Protocol changed')
    protocol=json.loads((experiment/'protocol.json').read_text())
    manifest=json.loads((experiment/'immutable_manifest.json').read_text())
    if hashlib.sha256(canonical(manifest)).hexdigest()!=protocol['immutable_manifest_sha256']:raise ValueError('Input manifest changed')
    for name,digest in manifest.items():
        if sha(experiment/'immutable'/name)!=digest:raise ValueError(f'Immutable input changed: {name}')
    return experiment,protocol


def fit(experiment):
    experiment,protocol=load_experiment(experiment)
    for source in (experiment/'immutable/code').glob('*.py'):
        if sha(source)!=sha(ROOT/'cs2_predictor'/source.name):raise ValueError('Code changed after freeze')
    frame=pd.read_csv(experiment/'immutable/dataset.csv',float_precision='round_trip')
    train=partition(frame,protocol)['train']
    ledger=FitLedger(experiment/'fit_ledger',protocol['allow_refit'])
    manifest={}
    stages={'evaluation':train}
    if protocol['allow_refit']:stages['refit']=frame
    for stage,sample in stages.items():
        folder=experiment/stage
        folder.mkdir(exist_ok=True)
        for kind in ('logistic','catboost'):
            path=folder/f'{kind}.joblib'
            if path.exists():raise FileExistsError('Model already exists; use analyze/collect, never repeat fit')
            ledger.claim(stage,kind,len(sample))
            print(f'FIT {stage}/{kind}: {len(sample)} original rows',flush=True)
            model=SymmetricBaselineClassifierV3(kind).fit(sample[RAW_COLUMNS],sample.y.astype(int))
            created_at=pd.Timestamp.now(tz='UTC').isoformat()
            artifact=save_inference(path,model,RAW_COLUMNS,kind,dict(role='challenger',stage=stage,
                dataset_sha256=protocol['dataset_sha256'],protocol_sha256=sha(experiment/'protocol.json'),
                train_rows=len(sample),created_at=created_at,cutoff=protocol['train_end_exclusive'] if stage=='evaluation' else protocol['old_test_end_exclusive']),sample)
            np.testing.assert_array_equal(model.predict_proba(frame[RAW_COLUMNS]),artifact['pipeline'].predict_proba(frame[RAW_COLUMNS]))
            assert model.input_schema==V3_SCHEMA and list(model.classes_)==[0,1]
            expected=SymmetricFeaturesV3().fit(sample[RAW_COLUMNS])
            assert expected.medians_==model.features_.medians_
            if model.scaler_ is not None:
                values=expected.transform(sample[RAW_COLUMNS]).to_numpy()
                np.testing.assert_allclose(model.scaler_.var_,(values**2).mean(axis=0),atol=1e-10)
            manifest[f'{stage}_{kind}']=dict(path=str(path.relative_to(experiment)),sha256=sha(path),created_at=created_at,
                model_version=f'{experiment.name}/{stage}/{kind}',schema=V3_SCHEMA,train_rows=len(sample),serialization_max_delta=0,
                parameters=safe(model.estimator_.get_params()))
    write_json(experiment/'models.json',manifest)
    check_integrity(experiment)


def check_integrity(experiment,check_database=True):
    protocol=json.loads((Path(experiment)/'protocol.json').read_text())
    for path,digest in json.loads((Path(experiment)/'protected_before.json').read_text()).items():
        if not check_database and Path(path).resolve()==Path(protocol['source_database']).resolve():continue
        if sha(path)!=digest:raise ValueError(f'Protected original changed: {path}')


def load_models(experiment):
    experiment,protocol=load_experiment(experiment)
    versions=json.loads((experiment/'models.json').read_text())
    models=dict(elo=None,constant_50=None)
    for kind in ('logistic','catboost'):
        original=joblib.load(experiment/f'immutable/evaluation/{kind}.joblib')['model']
        models[f'legacy_{kind}']=original
        models[f'legacy_{kind}_sym']=original
        row=versions[f'evaluation_{kind}']
        if sha(experiment/row['path'])!=row['sha256']:raise ValueError('Challenger checksum mismatch')
        models[f'{kind}_v3']=joblib.load(experiment/row['path'])['model']
    return models,versions


def predict_all(models,frame):
    result={}
    for name,model in models.items():
        if name=='constant_50':p=np.full(len(frame),.5)
        elif name.startswith('legacy_') and not name.endswith('_sym'):p=original_probability(model,frame)
        else:p=predict_frame(model,frame,RAW_COLUMNS)
        if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid operational probabilities')
        result[name]=p
    return result


def analyze(experiment):
    experiment,protocol=load_experiment(experiment)
    output=experiment/'analysis'
    output.mkdir(exist_ok=False)
    frame=pd.read_csv(experiment/'immutable/dataset.csv',float_precision='round_trip')
    metadata=pd.read_csv(experiment/'immutable/metadata.csv')
    frame=frame.merge(metadata[['id','tournament_id','tournament_name','tournament_source_key']],on='id',validate='one_to_one')
    parts=partition(frame,protocol)
    models,versions=load_models(experiment)
    result=dict(protocol=protocol,versions=versions,metrics={},by_bo={},paired_intervals={},swap={},
        stability={},temporal_status='exposed development evaluation only',publishable=False)
    rows,tournaments=[],[]
    all_predictions={}
    for split,sample in parts.items():
        predictions=predict_all(models,sample)
        all_predictions[split]=predictions
        export=sample[['id','start','end','y','best_of','history_count','tournament_id']].copy()
        result['metrics'][split]={name:score_summary(sample.y,p) for name,p in predictions.items()}
        result['by_bo'][split]={}
        for name,score in result['metrics'][split].items():
            export[f'p_{name}']=predictions[name]
            rows.append(dict(split=split,model=name,**{k:score[k] for k in ('n','log_loss','brier','accuracy','roc_auc','ece')}))
        export.to_csv(output/f'{split}_predictions.csv',index=False,float_format='%.17g')
        for bo in (1,3,5):
            mask=sample.best_of.to_numpy()==bo
            result['by_bo'][split][str(bo)]={name:score_summary(sample.y.to_numpy()[mask],p[mask]) if mask.any() else dict(n=0,reason='No matches') for name,p in predictions.items()}
        if split!='train':
            result['paired_intervals'][split]={}
            dates=sample.start.str[:10].to_numpy()
            for kind in ('logistic','catboost'):
                candidate=f'{kind}_v3'
                for reference in ('elo','constant_50',f'legacy_{kind}',f'legacy_{kind}_sym'):
                    result['paired_intervals'][split][candidate+' minus '+reference]=paired_block_intervals(
                        sample.y,predictions[candidate],predictions[reference],dates,**{k:protocol['bootstrap'][k] for k in ('repeats','seed')})
            for tid,group in sample.groupby('tournament_id'):
                indices=np.flatnonzero(sample.tournament_id.to_numpy()==tid)
                for name,p in predictions.items():
                    score=score_summary(sample.y.to_numpy()[indices],p[indices])
                    tournaments.append(dict(split=split,tournament_id=int(tid),tournament_name=group.tournament_name.iloc[0],
                        model=name,n=len(indices),low_support=len(indices)<10,**{k:score[k] for k in ('log_loss','brier','accuracy','roc_auc','ece')}))
    pd.DataFrame(rows).to_csv(output/'metrics.csv',index=False)
    pd.DataFrame(tournaments).to_csv(output/'tournaments.csv',index=False)
    reverse=swap_frame(frame,legacy_elo_sentinel=False)
    direct,inverse=predict_all(models,frame),predict_all(models,reverse)
    for name,p in direct.items():
        residual=np.abs(p+inverse[name]-1)
        result['swap'][name]=dict(max=float(residual.max()),mean=float(residual.mean()))
        if '_v3' in name or name.endswith('_sym') or name in ('elo','constant_50'):
            np.testing.assert_allclose(residual,0,atol=1e-12,rtol=0)
    stability_rows=[]
    test=parts['test']
    for kind in ('logistic','catboost'):
        model=models[f'{kind}_v3']
        original=predict_frame(model,test,RAW_COLUMNS)
        for bo in (1,3,5):
            probe=test.assign(best_of=bo)
            p=predict_frame(model,probe,RAW_COLUMNS)
            q=predict_frame(model,swap_frame(probe,legacy_elo_sentinel=False),RAW_COLUMNS)
            np.testing.assert_allclose(p+q,1,atol=1e-12)
            stability_rows.append(dict(model=kind,scenario=f'counterfactual_BO{bo}',mean_p=float(p.mean()),
                mean_abs_delta=float(np.abs(p-original).mean()),max_abs_delta=float(np.abs(p-original).max())))
        scenarios={f'history_count_{n}':test.assign(history_count=n) for n in (0,4,5,10,19,20)}
        scenarios.update(missing_rest_a=test.assign(rest_a=np.nan),missing_opp_strength_a=test.assign(opp_strength_a=np.nan),
                         missing_wr10_a=test.assign(wr10_a=np.nan),missing_elo=test.assign(elo_diff=np.nan))
        all_missing=test.copy()
        all_missing[RAW_COLUMNS]=np.nan
        all_missing['best_of']=5
        scenarios['all_features_missing']=all_missing
        for label,probe in scenarios.items():
            p=predict_frame(model,probe,RAW_COLUMNS)
            q=predict_frame(model,swap_frame(probe,legacy_elo_sentinel=False),RAW_COLUMNS)
            np.testing.assert_allclose(p+q,1,atol=1e-12)
            if label=='all_features_missing':np.testing.assert_allclose(p,.5,atol=1e-12)
            if label in ('history_count_0','history_count_4'):np.testing.assert_array_equal(p,baseline(probe))
            stability_rows.append(dict(model=kind,scenario=label,mean_p=float(p.mean()),mean_abs_delta=float(np.abs(p-original).mean()),
                max_abs_delta=float(np.abs(p-original).max()),max_swap=float(np.abs(p+q-1).max())))
        import io
        memory=io.BytesIO()
        joblib.dump(model,memory)
        memory.seek(0)
        np.testing.assert_array_equal(model.predict_proba(frame[RAW_COLUMNS]),joblib.load(memory).predict_proba(frame[RAW_COLUMNS]))
        result['stability'][kind]=dict(serialization_max_delta=0,refit='not performed: two-fit authorization' if not protocol['allow_refit'] else {})
        if protocol['allow_refit']:
            refit=joblib.load(experiment/versions[f'refit_{kind}']['path'])['model']
            for split,sample in parts.items():
                delta=np.abs(predict_frame(refit,sample,RAW_COLUMNS)-predict_frame(model,sample,RAW_COLUMNS))
                result['stability'][kind]['refit'][split]=dict(n=len(sample),mean_abs_delta=float(delta.mean()),max_abs_delta=float(delta.max()),
                    caution='Refit includes historical validation/test labels; instability diagnostic, not independent performance')
    pd.DataFrame(stability_rows).to_csv(output/'robustness.csv',index=False)
    result['missing_values']={c:int(frame[c].isna().sum()) for c in RAW_COLUMNS}
    check_integrity(experiment)
    write_json(output/'results.json',result)
    print(pd.DataFrame(rows).query("split != 'train'").to_string(index=False),flush=True)


def collect(experiment,db,root):
    experiment,protocol=load_experiment(experiment)
    models,versions=load_models(experiment)
    root=Path(root)
    sources=ImmutableJournal(root/'sources')
    records=ImmutableJournal(root/'predictions')
    snapshot=capture_current(db)
    digest=hashlib.sha256(canonical(snapshot)).hexdigest()
    source_path=sources.put('source:'+digest,snapshot)
    created,skipped,errors=[],[],[]
    team_names={r['id']:r['name'] for r in snapshot['teams']}
    at=pd.Timestamp.now(tz='UTC')
    future_start,future_end=(aware(protocol['prospective'][k]) for k in ('start','end'))
    targets=[m for m in snapshot['matches'] if m['status']=='not_started' and at<aware(m['start'])<future_end]
    for target in targets:
        key=experiment.name+':'+target['source_key']
        def builder():
            forecast_at=pd.Timestamp.now(tz='UTC')
            frame=frame_at(snapshot,target,forecast_at)
            probabilities=predict_all(models,frame)
            rows={}
            for name,p in probabilities.items():
                if name.endswith('_v3'):
                    kind=name[:-3]
                    meta=versions[f'evaluation_{kind}']
                    created_at,model_version=meta['created_at'],meta['model_version']+'#'+meta['sha256']
                else:
                    if name.startswith('legacy_'):
                        kind='logistic' if 'logistic' in name else 'catboost'
                        model_version=experiment.name+'/'+name+'#'+sha(experiment/f'immutable/evaluation/{kind}.joblib')
                    else:model_version=experiment.name+'/'+name+'#'+sha(experiment/'immutable_manifest.json')
                    created_at=protocol['frozen_at']
                rows[name]=dict(a=float(p[0]),b=float(1-p[0]),model_version=model_version,created_at=created_at)
            start=aware(target['start'])
            completed=pd.Timestamp.now(tz='UTC')
            return safe(dict(schema='prospective-baseline-v3-v1',as_of=forecast_at,prediction_completed_at=completed,
                model_bundle=experiment.name,protocol_sha256=sha(experiment/'protocol.json'),
                target=dict(**target,team_a_name=team_names[target['team_a']],team_b_name=team_names[target['team_b']]),
                source=dict(available_at=snapshot['available_at'],snapshot_sha256=digest,snapshot_path=str(source_path),
                            schema=snapshot['schema'],database_sha256=snapshot['database_sha256']),
                cohort='independent_future_test' if future_start<=start<future_end else 'warmup_excluded_from_final_test',
                features=frame[RAW_COLUMNS].iloc[0].to_dict(),history_count=int(frame.history_count.iloc[0]),
                engineered_features={k:models[k].features_.transform(frame[RAW_COLUMNS]).iloc[0].to_dict() for k in ('logistic_v3','catboost_v3')},
                probabilities=rows))
        try:
            path,is_new=write_prediction_once(records,key,builder)
            record=records.read(path)
            (created if is_new else skipped).append(dict(id=target['id'],source_key=target['source_key'],
                start=target['start'],cohort=record['cohort'],path=str(path)))
        except ValueError as exc:errors.append(dict(id=target['id'],error=str(exc)))
    report=dict(created=created,skipped=skipped,errors=errors,source_excluded=snapshot['excluded'],
                source_available_at=snapshot['available_at'],source_path=str(source_path),models_fixed=True,
                final_test_start=protocol['prospective']['start'],final_test_end=protocol['prospective']['end'])
    runs=ImmutableJournal(root/'collection_runs')
    runs.put('collection:'+snapshot['available_at'],report)
    check_integrity(experiment,check_database=False)
    print(f'Prospective records: {len(created)} new, {len(skipped)} existing, {len(errors)} rejected',flush=True)
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['prepare','fit','analyze','collect'])
    parser.add_argument('--experiment',required=True,type=Path)
    parser.add_argument('--db',type=Path,default=ROOT/'data/cs2.db')
    parser.add_argument('--journal',type=Path,default=ROOT/'data/prospective_v3')
    parser.add_argument('--allow-refit',action='store_true',help='Only with explicit authorization for four fits')
    args=parser.parse_args()
    if args.phase=='prepare':prepare(args.experiment,args.db,args.allow_refit)
    elif args.phase=='fit':fit(args.experiment)
    elif args.phase=='analyze':analyze(args.experiment)
    else:collect(args.experiment,args.db,args.journal)


if __name__=='__main__':main()

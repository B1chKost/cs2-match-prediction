"""One fixed two-model experiment; no DB writes, API calls, search or refit.

Run only after pre_retrain_tests.xml passed. Existing results are never replaced.
If an interruption occurs after a fit, --resume reuses its saved artifact.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from cs2_predictor.artifacts import save_inference
from cs2_predictor.features import baseline
from cs2_predictor.modeling import metrics, predict_frame
from cs2_predictor.symmetric import RAW_COLUMNS, SymmetricBaselineClassifier, ml_probability, probability_one, swap_frame

BASE = ROOT/'artifacts/baseline_stabilization_v1'
FROZEN = BASE/'immutable'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def original_prediction(model, frame):
    p=probability_one(model,frame[RAW_COLUMNS].fillna(-999))
    weight=np.where(frame.history_count<5,0,np.minimum(frame.history_count/20,1))
    return np.clip(baseline(frame)*(1-weight)+p*weight,.01,.99)


def reliability(y,p):
    bins=np.minimum((p*10).astype(int),9)
    rows=[]
    for i in range(10):
        mask=bins==i
        rows.append(dict(bin=i,lower=i/10,upper=(i+1)/10,n=int(mask.sum()),
                         mean_probability=float(p[mask].mean()) if mask.any() else None,
                         observed_rate=float(y[mask].mean()) if mask.any() else None))
    ece=sum(r['n']/len(y)*abs(r['mean_probability']-r['observed_rate']) for r in rows if r['n'])
    return float(ece),rows


def run(resume=False):
    for entry in json.loads((FROZEN/'sha256.json').read_text(encoding='utf-8-sig')):
        assert sha(FROZEN/entry['path'])==entry['sha256'], entry
    suites=ElementTree.parse(BASE/'pre_retrain_tests.xml').getroot()
    assert sum(int(v.get('tests',0)) for v in suites.iter('testsuite'))>=11
    assert all(int(v.get('failures',0))==int(v.get('errors',0))==0 for v in suites.iter('testsuite'))
    protocol=json.loads((BASE/'protocol.json').read_text(encoding='utf-8'))
    output=BASE/'experiment'
    output.mkdir(exist_ok=resume)
    source_files=[ROOT/'cs2_predictor'/f for f in ('symmetric.py','modeling.py','artifacts.py','comparison.py','features.py')]+[Path(__file__),BASE/'protocol.json',BASE/'pre_retrain_tests.xml']
    lock={str(p.relative_to(ROOT)):sha(p) for p in source_files}
    if resume:
        assert json.loads((output/'code_before_fit.json').read_text(encoding='utf-8'))==lock
    else:
        write_json(output/'code_before_fit.json',lock)
    source=ROOT/'artifacts/challengers'/protocol['source_bundle']
    originals=list(source.rglob('*'))+list((ROOT/'artifacts/56ed9d02bd744c9d837bd22bdff705d9').rglob('*'))+[ROOT/'data/cs2.db']
    originals={str(p.relative_to(ROOT)):sha(p) for p in originals if p.is_file()}
    frame=pd.read_csv(FROZEN/'original_bundle/model_ready.csv',float_precision='round_trip')
    times=lambda c:pd.to_datetime(frame[c],utc=True,format='ISO8601')
    train_end=pd.Timestamp(protocol['train_end_exclusive'])
    val_end=pd.Timestamp(protocol['validation_end_exclusive'])
    cutoff=pd.Timestamp(protocol['old_test_end_exclusive'])
    subsets={'train':frame[(times('start')<train_end)&(times('end')<train_end)],
             'validation_exposed':frame[(times('start')>=train_end)&(times('end')<val_end)],
             'test_exposed':frame[(times('start')>=val_end)&(times('end')<cutoff)]}
    assert [len(v) for v in subsets.values()]==[521,142,129]
    assert max(pd.to_datetime(subsets['train'].end,utc=True))<min(pd.to_datetime(subsets['validation_exposed'].start,utc=True))
    train=subsets['train']
    train[['id','start','end','y']].to_csv(output/'train_ids.csv',index=False)
    fits=[]
    corrected={}
    for kind in ('logistic','catboost'):
        path=output/f'{kind}.joblib'
        marker=output/f'{kind}_fit_started.json'
        if path.exists():
            assert resume
            artifact=joblib.load(path)
        else:
            if marker.exists():
                raise RuntimeError('Fit was started but artifact not saved; do not automatically retrain')
            write_json(marker,dict(kind=kind,rows=len(train),augmented_rows=2*len(train),fit_count=1))
            print(f'FIT {kind}: 521 original rows; 1042 half-weight orientations',flush=True)
            model=SymmetricBaselineClassifier(kind).fit(train[RAW_COLUMNS],train.y.astype(int))
            artifact=save_inference(path,model,RAW_COLUMNS,kind,
                      dict(role='experimental-only',stage='evaluation',protocol_sha256=sha(BASE/'protocol.json'),
                           train_rows=len(train),trained_until=protocol['train_end_exclusive'],
                           created_at=pd.Timestamp.now(tz='UTC').isoformat()),train)
        corrected[kind]=artifact['model']
        fits.append(dict(kind=kind,fit_count=1,rows=corrected[kind].train_rows_,artifact_sha256=sha(path)))
    frozen_models={kind:joblib.load(FROZEN/f'original_bundle/evaluation/{kind}.joblib')['model'] for kind in ('logistic','catboost')}
    models={'elo':None,**{f'{k}_original':v for k,v in frozen_models.items()},
            **{f'{k}_sym':v for k,v in frozen_models.items()},**{f'{k}_v2':v for k,v in corrected.items()}}
    table=[]
    all_metrics={}
    calibration=[]
    for split,sample in subsets.items():
        if split=='train':
            continue
        preds=sample[['id','start','end','y','history_count']].copy()
        all_metrics[split]={}
        for name,model in models.items():
            p=original_prediction(model,sample) if name.endswith('_original') else predict_frame(model,sample,RAW_COLUMNS)
            preds[f'p_{name}']=p
            score=metrics(sample.y,p)
            ece,bins=reliability(sample.y.to_numpy(),p)
            score['ece_10_uniform']=ece
            all_metrics[split][name]=score
            calibration.extend(dict(split=split,model=name,**b) for b in bins)
            table.append(dict(split=split,model=name,n=len(sample),log_loss=score['log_loss'],brier=score['brier'],accuracy=score['accuracy'],ece=ece))
        preds.to_csv(output/f'{split}_predictions.csv',index=False,float_format='%.17g')
    pd.DataFrame(table).to_csv(output/'metrics.csv',index=False)
    pd.DataFrame(calibration).to_csv(output/'calibration.csv',index=False)
    swaps={}
    for name,model in models.items():
        rows=[]
        for bo in (1,3,5,None):
            probe=frame.assign(best_of=bo)
            predict=original_prediction if name.endswith('_original') else lambda m,f:predict_frame(m,f,RAW_COLUMNS)
            residual=np.abs(predict(model,probe)+predict(model,swap_frame(probe))-1)
            rows.append(dict(best_of=bo,max_residual=float(residual.max()),mean_residual=float(residual.mean())))
            if not name.endswith('_original'):
                np.testing.assert_allclose(residual,0,atol=1e-12,rtol=0)
        swaps[name]=rows
    roundtrip={}
    for kind,model in corrected.items():
        artifact=joblib.load(output/f'{kind}.joblib')
        np.testing.assert_array_equal(model.predict_proba(frame[RAW_COLUMNS]),artifact['pipeline'].predict_proba(frame[RAW_COLUMNS]))
        np.testing.assert_array_equal(model.predict_proba(frame[RAW_COLUMNS]),model.predict_proba(frame[RAW_COLUMNS].fillna(-999)))
        for bo in (1,3,5,None):
            equal=frame.copy().assign(elo_diff=0,best_of=bo)
            for p in ('wr5','wr10','wr20','count30','rest','h2h','opp_strength'):
                equal[f'{p}_b']=equal[f'{p}_a']
            np.testing.assert_allclose(model.predict_proba(equal[RAW_COLUMNS])[:,1],.5,atol=1e-12)
        transformed=model.features_.transform(frame[RAW_COLUMNS])
        assert np.isfinite(transformed).all().all()
        pd.DataFrame({'feature':model.features_.get_feature_names_out()}).to_csv(output/f'{kind}_schema.csv',index=False)
        write_json(output/f'{kind}_preprocessing.json',dict(medians=model.features_.medians_,
                   scale=model.scaler_.scale_.tolist() if model.scaler_ is not None else None,
                   signed_missing_indicators='always present, A missing minus B missing',h2h_excluded=True))
        roundtrip[kind]=dict(exact=True,max_probability_delta=0,missing_sentinel_equivalent=True,all_equal_teams_neutral=True)
    old_test=pd.read_csv(FROZEN/'original_bundle/historical_test.csv').set_index('id')
    test=subsets['test_exposed']
    frozen_deltas={k:float(np.max(np.abs(original_prediction(m,test)-old_test.loc[test.id,f'p_{k}'].to_numpy()))) for k,m in frozen_models.items()}
    assert max(frozen_deltas.values())<1e-12
    audit=json.loads((ROOT/'data/spirit_furia_audit/audit.json').read_text(encoding='utf-8'))
    spirit=pd.DataFrame(audit['frame'])
    spirit_table=[]
    for bo in (1,3,5):
        probe=spirit.assign(best_of=bo)
        for kind in ('logistic','catboost'):
            refit=joblib.load(FROZEN/f'original_bundle/refit/{kind}.joblib')['model']
            spirit_table.append(dict(best_of=bo,model=kind,original_refit=float(original_prediction(refit,probe)[0]),
                                     sym_refit=float(predict_frame(refit,probe,RAW_COLUMNS)[0]),
                                     original_evaluation=float(original_prediction(frozen_models[kind],probe)[0]),
                                     sym_evaluation=float(predict_frame(frozen_models[kind],probe,RAW_COLUMNS)[0]),
                                     corrected_evaluation=float(predict_frame(corrected[kind],probe,RAW_COLUMNS)[0])))
    pd.DataFrame(spirit_table).to_csv(output/'spirit_furia.csv',index=False)
    integrity={p:sha(ROOT/p)==h for p,h in originals.items()}
    assert all(integrity.values())
    assert lock=={str(p.relative_to(ROOT)):sha(p) for p in source_files}
    result=dict(protocol=protocol,fit_log=fits,metrics=all_metrics,swap=swaps,serialization=roundtrip,
                historical_snapshot_max_delta=frozen_deltas,spirit_furia=spirit_table,integrity=integrity,
                final_independent_test=dict(status='pending future period',n=0,metrics=None))
    write_json(output/'results.json',result)
    print(pd.DataFrame(table).to_string(index=False),flush=True)
    print('Integrity and all fitted-model swap/serialization assertions passed.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    run(parser.parse_args().resume)

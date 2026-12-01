"""Offline frozen-model audit, or explicitly requested controlled ML validation.

Default: no classifier fitting. --train: exactly one LR and one CatBoost fit,
fixed audited train IDs/hyperparameters, no tuning, no production registration.
Old holdouts remain exposed; this command cannot certify promotion from them.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from .artifacts import save_inference
from .features import baseline
from .ml_report import comparison_report
from .modeling import predict_frame
from .quality import audit_temporal_partition
from .symmetric import RAW_COLUMNS,SCHEMA,SymmetricBaselineClassifier,SymmetricFeatures,probability_one,swap_frame

FIXTURES=Path(__file__).resolve().parents[1]/'tests/fixtures/continuous'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original_probability(model,frame):
    p=probability_one(model,frame[RAW_COLUMNS].fillna(-999))
    weight=np.where(frame.history_count<5,0,np.minimum(frame.history_count/20,1))
    return np.clip(baseline(frame)*(1-weight)+p*weight,.01,.99)


def run(output,train=False,fixtures=FIXTURES):
    manifest=json.loads((fixtures/'sha256.json').read_text())
    for name,digest in manifest.items():
        if sha(fixtures/name)!=digest:
            raise ValueError(f'Frozen dataset/model checksum mismatch: {name}')
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((fixtures/'protocol.json').read_text())
    golden=json.loads((fixtures/'golden.json').read_text())
    frame=pd.read_csv(fixtures/'history.csv',float_precision='round_trip')
    start,end=(pd.to_datetime(frame[c],utc=True,format='ISO8601') for c in ('start','end'))
    vb,tb,cut=map(pd.Timestamp,(protocol['train_end_exclusive'],protocol['validation_end_exclusive'],protocol['old_test_end_exclusive']))
    splits=dict(train=frame[(start<vb)&(end<vb)],validation=frame[(start>=vb)&(end<tb)],test=frame[(start>=tb)&(end<cut)])
    issues=audit_temporal_partition(splits['train'],splits['validation'],splits['test'],vb,tb,cut)
    if issues:
        raise ValueError(f'Invalid temporal partition: {issues}')
    if [len(v) for v in splits.values()]!=[521,142,129]:
        raise ValueError('Frozen training IDs/sizes changed; explicit new dataset version required')
    versions={}
    models={}
    for kind in ('logistic','catboost'):
        original=joblib.load(fixtures/f'evaluation/{kind}.joblib')['model']
        if train:
            corrected=SymmetricBaselineClassifier(kind).fit(splits['train'][RAW_COLUMNS],splits['train'].y.astype(int))
            path=output/f'{kind}.joblib'
            save_inference(path,corrected,RAW_COLUMNS,kind,dict(role='experimental',dataset_sha256=sha(fixtures/'history.csv'),
                train_end=vb.isoformat(),created_at=pd.Timestamp.now(tz='UTC').isoformat()),splits['train'])
        else:
            path=fixtures/f'corrected/{kind}.joblib'
            corrected=joblib.load(path)['model']
        models[kind]=(original,corrected)
        versions[kind]=dict(original=sha(fixtures/f'evaluation/{kind}.joblib'),corrected=sha(path))
    expected_prep=SymmetricFeatures().fit(splits['train'][RAW_COLUMNS])
    metadata=dict(dataset_version=golden['dataset_version'],dataset_sha256=sha(fixtures/'history.csv'),
                  feature_schema=dict(original='baseline-16-v1',corrected=SCHEMA),model_version=versions,
                  boundaries=dict(train_end=vb.isoformat(),validation_end=tb.isoformat(),test_end=cut.isoformat()),
                  sizes={k:len(v) for k,v in splits.items()},holdout_status='exposed; diagnostic only',
                  purged_ids=sorted(set(frame.id)-set().union(*(set(v.id) for v in splits.values()))),
                  future_test_start=protocol['future_test_start_inclusive'],future_test_end=protocol['future_test_start_end_exclusive'])
    report=dict(metadata=metadata,training_performed=train,fit_count=2 if train else 0,publishable=False,
                publication_blockers=['No independent final test: historical validation/test previously exposed',
                                      'Known unresolved defects and ML quality require reviewed investigation'],
                comparisons={},structural_checks={},missing_values={c:int(frame[c].isna().sum()) for c in RAW_COLUMNS})
    rows=[]
    for split in ('validation','test'):
        sample=splits[split]
        report['comparisons'][split]={}
        predictions=sample[['id','start','end','y']].copy()
        for kind,(original,corrected) in models.items():
            arrays=dict(original=original_probability(original,sample),symmetrized=predict_frame(original,sample,RAW_COLUMNS),
                        corrected=predict_frame(corrected,sample,RAW_COLUMNS),elo=baseline(sample))
            indexed={k:pd.Series(p,index=sample.id) for k,p in arrays.items()}
            part=comparison_report(sample,indexed,metadata)
            report['comparisons'][split][kind]=part
            for name,score in part['metrics'].items():
                rows.append(dict(split=split,kind=kind,model=name,n=len(sample),
                                 **{k:score[k] for k in ('log_loss','brier','accuracy','ece')}))
                predictions[f'{kind}_{name}']=arrays[name]
        predictions.to_csv(output/f'{split}_predictions.csv',index=False,float_format='%.17g')
    for kind,(original,corrected) in models.items():
        if corrected.features_.medians_!=expected_prep.medians_:
            raise AssertionError('Preprocessing statistics do not match train-only data')
        swapped=swap_frame(frame)
        deviations={}
        for label,model in (('symmetrized',original),('corrected',corrected)):
            for bo in (1,3,5):
                x=frame.assign(best_of=bo)
                reverse=swapped.assign(best_of=bo)
                residual=np.abs(predict_frame(model,x,RAW_COLUMNS)+predict_frame(model,reverse,RAW_COLUMNS)-1)
                np.testing.assert_allclose(residual,0,rtol=0,atol=1e-12)
                deviations[f'{label}_bo{bo}']=float(residual.max())
        transformed=corrected.features_.transform(frame[RAW_COLUMNS])
        np.testing.assert_allclose(corrected.features_.transform(swapped[RAW_COLUMNS]),-transformed,atol=1e-12)
        assert np.isfinite(transformed).all().all()
        import io
        memory=io.BytesIO()
        joblib.dump(corrected,memory)
        memory.seek(0)
        np.testing.assert_array_equal(corrected.predict_proba(frame[RAW_COLUMNS]),joblib.load(memory).predict_proba(frame[RAW_COLUMNS]))
        report['structural_checks'][kind]=dict(swap_deviations=deviations,serialization_max_delta=0,
                train_only_preprocessing=True,feature_names=corrected.features_.get_feature_names_out().tolist())
    for name,digest in manifest.items():
        assert sha(fixtures/name)==digest
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    pd.DataFrame(rows).to_csv(output/'metrics.csv',index=False)
    lines=['# ML regression report','',f"Dataset: {metadata['dataset_version']} ({metadata['dataset_sha256']}).",
           '',f'Classifier fitting performed: {train}; fit count: {report["fit_count"]}.',
           '', '**Historical holdouts are exposed. Independent final evaluation pending. Publication is not approved.**','',
           '| Split | Kind | Version | n | Log Loss | Brier | Accuracy | ECE |','|---|---|---|---:|---:|---:|---:|---:|']
    lines += [f"| {r['split']} | {r['kind']} | {r['model']} | {r['n']} | {r['log_loss']:.6f} | {r['brier']:.6f} | {r['accuracy']:.4%} | {r['ece']:.6f} |" for r in rows]
    lines += ['', 'Degradations (not automatically treated as code errors):','']
    for split,parts in report['comparisons'].items():
        for kind,part in parts.items():
            for name,degraded in part['degradations'].items():
                if degraded:
                    lines.append(f"- {split}/{kind}/{name}: {', '.join(degraded)} vs same-model original; investigation required.")
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'ML report saved: {output}; fits={report["fit_count"]}; publishable=False')
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--train',action='store_true',help='Explicit Level 3: controlled training, never promotion')
    parser.add_argument('--require-publishable',action='store_true',help='Fail closed for release: historical diagnostics alone never suffice')
    args=parser.parse_args()
    result=run(args.output,args.train)
    if args.require_publishable and not result['publishable']:
        print('Publication blocked: independent final test and review are required.',file=sys.stderr)
        return 2
    return 0


if __name__=='__main__':
    sys.exit(main())

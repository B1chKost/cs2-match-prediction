"""Inference-only research, separate from the frozen production inference code.

Run as ``python -m scripts.investigate_baseline --output <new-directory>``.
No fitting, database queries, network, candidate selection or promotion.
Counterfactual scores are confined to exposed historical validation.
"""
import argparse
from contextlib import ExitStack
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / 'artifacts/challengers/baseline_v3_controlled_20261115'
PROTOCOL = ROOT / 'reports/baseline_investigation_20261116_v1/protocol.json'


def loss_rows(y, p):
    """Per-match LL with the same fixed clipping as modeling.metrics."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or not len(y) or len(y) != len(p):
        raise ValueError('Expected matching nonempty 1-D outcomes and probabilities')
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Expected binary outcomes and finite probabilities in 0..1')
    p = np.clip(p, .001, .999)
    return -(y*np.log(p) + (1-y)*np.log1p(-p))


def loss_by_group(y, candidate, reference, groups):
    left, right = loss_rows(y, candidate), loss_rows(y, reference)
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(groups) != len(left):
        raise ValueError('Group labels must match outcomes')
    records = []
    for group in np.unique(groups):
        mask = groups == group
        records.append(dict(group=group, n=int(mask.sum()), candidate_ll=float(left[mask].mean()),
                            reference_ll=float(right[mask].mean()),
                            delta_total_contribution=float((left[mask]-right[mask]).sum()/len(left))))
    return pd.DataFrame(records)


def linear_contributions(model, frame):
    """Exact additive LR logits using fitted features/scale; never fit anything."""
    features = model.features_.transform(frame)
    if np.any(np.asarray(model.estimator_.intercept_) != 0):
        raise ValueError('Diagnostic expects the declared zero-intercept LR')
    return features * (model.estimator_.coef_[0] / model.scaler_.scale_)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    # PowerShell-created historical reports may carry a UTF-8 BOM.
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, payload):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False,
                  default=lambda v: v.item() if isinstance(v, np.generic) else str(v))


def demo_diagnostics():
    """Only the synthetic generator exposes true probabilities; never CS2 labels."""
    from cs2_predictor.features import build_features, baseline
    from cs2_predictor.modeling import metrics
    report = read_json(ROOT/'data/demo-training-report.json')
    csv = pd.read_csv(ROOT/'examples/demo.csv', keep_default_na=False)
    rng, verified, records, oracle = random.Random(42), True, [], {}
    for i, row in enumerate(csv.to_dict('records')):
        a, b = rng.sample(range(8), 2)
        q = 1/(1+10**((b-a)/8))
        winner = a if rng.random() < q else b
        verified &= (row['id'] == f'demo-{i}' and row['team_a_id'] == f'demo-team-{a}'
                     and row['team_b_id'] == f'demo-team-{b}' and row['best_of'] == [1,3,5][i%3]
                     and (not row['winner_id'] or row['winner_id'] == f'demo-team-{winner}'))
        if row['status'] == 'finished':
            records.append(SimpleNamespace(id=i, start=row['start'], end=row['end'], status='finished',
                                           team_a=f'demo-team-{a}', team_b=f'demo-team-{b}',
                                           winner=f'demo-team-{winner}', best_of=row['best_of']))
            oracle[i] = q
    if not verified:
        raise ValueError('Saved demo CSV differs from the audited generator; cannot assign oracle probabilities')
    frame = build_features(records)
    at = pd.to_datetime(frame.start, utc=True, format='ISO8601')
    end = pd.to_datetime(frame.end, utc=True, format='ISO8601')
    splits = dict(train=frame[(at >= pd.Timestamp(report['window_start'])) & (end < pd.Timestamp(report['validation_start']))],
                  validation=frame[(at >= pd.Timestamp(report['validation_start'])) & (end < pd.Timestamp(report['test_start']))],
                  test=frame[(at >= pd.Timestamp(report['test_start'])) & (end < pd.Timestamp(report['cutoff']))])
    result = dict(generator_verified=verified, report_demo=report['demo'], splits={},
                  warning='Known generator oracle, not an achievable CS2 forecast or independently estimated Bayes error')
    for split, sample in splits.items():
        if len(sample) != report['sizes'][split]:
            raise ValueError('Demo split differs from attached report')
        q = np.array([oracle[i] for i in sample.id])
        empirical = metrics(sample.y, baseline(sample))
        if split != 'train':
            np.testing.assert_allclose(empirical['log_loss'], report[split]['elo']['log_loss'], atol=1e-12)
        result['splits'][split] = dict(n=len(sample), elo=empirical['log_loss'],
                                      oracle_empirical_ll=float(loss_rows(sample.y,q).mean()),
                                      oracle_expected_ll=float((-q*np.log(q)-(1-q)*np.log1p(-q)).mean()),
                                      best_of_counts=sample.best_of.value_counts().sort_index().to_dict())
    result['report_selected'] = report['selected']
    return result


def map_diagnostics(output):
    """Reproduce existing map walk-forward scores; no new fits/interventions."""
    import joblib
    from cs2_predictor.experiment_stats import score_summary
    source=ROOT/'reports/history_elo_v1/run'
    report=read_json(source/'report.json')
    rows={r['id']:r for r in read_json(source/'development_dataset.json')}
    saved=pd.DataFrame(read_json(source/'validation_predictions.json'))
    scores,structure=[],[]
    for fold in report['folds']:
        va=[rows[i] for i in fold['validation_ids']]
        tr=[rows[i] for i in fold['train_ids']]
        if {r['series_id'] for r in tr}&{r['series_id'] for r in va}:
            raise AssertionError('Map series overlap across train/validation')
        for kind in ('Elo','A','B'):
            model=joblib.load(source/f'fold_{fold["fold"]}_{kind}.joblib')
            p=model.predict(va)
            expected=saved[(saved.fold==fold['fold'])&(saved.model==kind)]
            if list(expected.map_id)!=fold['validation_ids']:
                raise AssertionError('Map prediction order differs')
            np.testing.assert_array_equal(expected.y,[r['team_a_win'] for r in va])
            np.testing.assert_allclose(p,expected.p,atol=2e-15,rtol=0)
            score=score_summary(expected.y,p)
            scores.append(dict(fold=fold['fold'],model=kind,**{k:score[k] for k in ('n','log_loss','brier','accuracy','roc_auc','ece')}))
            if kind!='Elo':
                x=model.matrix(tr)
                structure.append(dict(fold=fold['fold'],model=kind,train_maps=len(tr),
                                      train_series=len({r['series_id'] for r in tr}),raw_inputs=len(model.input_columns),
                                      map_types=len(model.maps),expanded_inputs=x.shape[1],
                                      active_inputs=int(np.any(x!=0,axis=0).sum()),matrix_rank=int(np.linalg.matrix_rank(x)),
                                      event_inputs_used=any(k in model.input_columns for k in ('adr_diff','trade_diff','opening_diff'))))
    for name,group in saved.groupby('model'):
        score=score_summary(group.y,group.p)
        np.testing.assert_allclose(score['log_loss'],report['pooled'][name]['log_loss'],atol=1e-14)
        scores.append(dict(fold='pooled',model=name,**{k:score[k] for k in ('n','log_loss','brier','accuracy','roc_auc','ece')}))
    pd.DataFrame(scores).to_csv(output/'map_frozen_metrics.csv',index=False)
    pd.DataFrame(structure).to_csv(output/'map_feature_support.csv',index=False)
    return dict(reproduced=True,new_fits=0,test_evaluated=False,validation_maps=int(saved.map_id.nunique()),
                validation_series=int(saved.series_id.nunique()),
                caution='Previously exposed research windows; series-dependent maps, retrospective identities/availability')


def run(output):
    from catboost import CatBoostClassifier
    from sklearn.linear_model import LogisticRegression
    from cs2_predictor.controlled_v3 import load_models, partition, predict_all
    from cs2_predictor.experiment_stats import score_summary
    from cs2_predictor.features import baseline
    from cs2_predictor.modeling import predict_frame
    from cs2_predictor.symmetric import RAW_COLUMNS, PAIRS, SymmetricBaselineClassifier, swap_frame
    from cs2_predictor.symmetric_v3 import SymmetricBaselineClassifierV3

    output = Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):
        raise ValueError('Write research outputs only to a new reports/ directory')
    output.mkdir(parents=True, exist_ok=False)
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    write_json(output/'protocol.json', protocol)
    protected = [ROOT/'data/cs2.db', *sorted((ROOT/'artifacts').rglob('*.joblib'))]
    sources = [PROTOCOL, Path(__file__), ROOT/'examples/demo.csv', ROOT/'data/demo-training-report.json',
               *sorted(p for p in EXPERIMENT.rglob('*') if p.is_file()),
               *sorted((ROOT/'reports/history_elo_v1/run').glob('*.json')),
               *sorted((ROOT/'reports/history_elo_v1/run').glob('*.joblib')),
               *sorted((ROOT/'cs2_predictor').glob('*.py'))]
    before = {str(p.relative_to(ROOT)):sha(p) for p in set(protected+sources) if p.is_file()}
    write_json(output/'hashes_before.json', before)

    with ExitStack() as stack:
        for cls in (LogisticRegression, CatBoostClassifier, SymmetricBaselineClassifier, SymmetricBaselineClassifierV3):
            stack.enter_context(patch.object(cls, 'fit', side_effect=AssertionError('Research fit budget is zero')))
        models, _ = load_models(EXPERIMENT)
        frozen_protocol = json.loads((EXPERIMENT/'protocol.json').read_text(encoding='utf-8'))
        frame = pd.read_csv(EXPERIMENT/'immutable/dataset.csv', float_precision='round_trip')
        metadata = pd.read_csv(EXPERIMENT/'immutable/metadata.csv')
        frame = frame.merge(metadata[['id','tournament_id','tournament_name','source_key']], on='id', validate='one_to_one')
        parts = partition(frame, frozen_protocol)
        metrics_rows, loss_groups, slice_rows, contracts, history_slices = [], [], [], [], []
        predictions = {}
        for split, sample in parts.items():
            pred = predict_all(models, sample)
            predictions[split] = pred
            saved = pd.read_csv(EXPERIMENT/f'analysis/{split}_predictions.csv', float_precision='round_trip')
            if not saved.id.equals(sample.id.reset_index(drop=True)):
                raise AssertionError('Frozen IDs/order differ')
            for name, p in pred.items():
                np.testing.assert_allclose(p, saved[f'p_{name}'], atol=2e-15, rtol=0)
                score = score_summary(sample.y, p)
                np.testing.assert_allclose(score['log_loss'], loss_rows(sample.y,p).mean(), atol=1e-15)
                metrics_rows.append(dict(split=split, model=name, **{k:score[k] for k in ('n','log_loss','brier','accuracy','roc_auc','ece')}))
                groups = loss_by_group(sample.y, p, pred['elo'], sample.best_of.to_numpy())
                loss_groups.extend(groups.assign(split=split,model=name).to_dict('records'))
                confidence = np.maximum(p,1-p)
                for lo, hi in ((.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1.000001)):
                    mask = (confidence >= lo) & (confidence < hi)
                    if mask.any():
                        slice_rows.append(dict(split=split,model=name,confidence_lo=lo,n=int(mask.sum()),
                                               mean_confidence=float(confidence[mask].mean()),
                                               accuracy=float(((p[mask]>=.5)==sample.y.to_numpy()[mask]).mean()),
                                               log_loss=float(loss_rows(sample.y.to_numpy()[mask],p[mask]).mean())))
                if name.endswith('_v3'):
                    raw = models[name].predict_proba(sample[RAW_COLUMNS])[:,1]
                    w = np.where(sample.history_count<5,0,np.minimum(sample.history_count/20,1))
                    blend = baseline(sample)*(1-w)+raw*w
                    contracts.append(dict(split=split,model=name,history_min=int(sample.history_count.min()),
                                          hard_fallback=int((w==0).sum()),blended=int(((w>0)&(w<1)).sum()),
                                          clipped=int(((blend<.01)|(blend>.99)).sum()),raw_ll=float(loss_rows(sample.y,raw).mean()),
                                          final_ll=score['log_loss'],min_p=float(p.min()),max_p=float(p.max()),
                                          metric_clip_active=int(((p<.001)|(p>.999)).sum())))
                    for lo,hi in ((0,5),(5,20),(20,np.inf)):
                        mask=(sample.history_count.to_numpy()>=lo)&(sample.history_count.to_numpy()<hi)
                        if mask.any():
                            history_slices.append(dict(split=split,model=name,history_lo=lo,
                                history_hi=hi if np.isfinite(hi) else None,n=int(mask.sum()),
                                raw_ll=float(loss_rows(sample.y.to_numpy()[mask],raw[mask]).mean()),
                                final_ll=float(loss_rows(sample.y.to_numpy()[mask],p[mask]).mean()),
                                elo_ll=float(loss_rows(sample.y.to_numpy()[mask],baseline(sample)[mask]).mean())))
        pd.DataFrame(metrics_rows).to_csv(output/'metrics.csv',index=False)
        pd.DataFrame(loss_groups).to_csv(output/'loss_by_bo.csv',index=False)
        pd.DataFrame(slice_rows).to_csv(output/'loss_by_confidence.csv',index=False)
        pd.DataFrame(contracts).to_csv(output/'fallback_clipping.csv',index=False)
        pd.DataFrame(history_slices).to_csv(output/'loss_by_history.csv',index=False)

        lr, train, val = models['logistic_v3'], parts['train'], parts['validation']
        columns = lr.features_.get_feature_names_out()
        z = lr.features_.transform(train[RAW_COLUMNS])
        support = pd.DataFrame(dict(feature=columns,nonzero_train=(z!=0).sum().to_numpy(),
                                    train_scale=lr.scaler_.scale_,coefficient=lr.estimator_.coef_[0]))
        support['raw_coefficient'] = support.coefficient/support.train_scale
        contributions = linear_contributions(lr, val[RAW_COLUMNS])
        np.testing.assert_allclose(contributions.sum(axis=1),
                                   lr.estimator_.decision_function(lr.scaler_.transform(lr.features_.transform(val[RAW_COLUMNS]))),atol=1e-12)
        contributions.assign(id=val.id.to_numpy()).to_csv(output/'validation_logit_contributions.csv',index=False)
        # Unchanged historical test attribution, without ablation or candidate selection.
        test=parts['test']
        linear_contributions(lr,test[RAW_COLUMNS]).assign(id=test.id.to_numpy()).to_csv(output/'test_frozen_logit_contributions.csv',index=False)
        support.to_csv(output/'feature_support.csv',index=False)
        profiles=[]
        for split,sample in parts.items():
            features=lr.features_.transform(sample[RAW_COLUMNS])
            for c in RAW_COLUMNS:
                observed=train[c].dropna()
                low,high=(float(observed.min()),float(observed.max())) if len(observed) else (None,None)
                outside=int(((sample[c]<low)|(sample[c]>high)).sum()) if low is not None else int(sample[c].notna().sum())
                profiles.append(dict(split=split,feature=c,n=len(sample),missing=int(sample[c].isna().sum()),
                                     train_min=low,train_max=high,outside_train_range=outside))
            for c in columns:
                if '__bo5' in c and (z[c]!=0).any():
                    profiles.append(dict(split=split,feature='engineered:'+c,n=len(sample),missing=0,
                                         train_min=float(z[c].min()),train_max=float(z[c].max()),
                                         outside_train_range=int(((features[c]<z[c].min())|(features[c]>z[c].max())).sum())))
        pd.DataFrame(profiles).to_csv(output/'feature_coverage_shift.csv',index=False)
        train_corr=z.loc[:,(z!=0).any()].corr()
        pairs=[dict(left=a,right=b,correlation=float(train_corr.loc[a,b])) for i,a in enumerate(train_corr.columns)
               for b in train_corr.columns[i+1:] if abs(train_corr.loc[a,b])>=.8]
        pd.DataFrame(pairs).to_csv(output/'train_correlations.csv',index=False)

        ablations=[]
        masks=dict(no_bo_interactions=np.array(['__' in c for c in columns]),
                   no_bo5_interactions=np.array([c.endswith('__bo5') for c in columns]))
        for group,prefixes in dict(rest=('rest_',),activity=('count30_',),opponent_strength=('opp_strength_',),
                                   form=('wr5_','wr10_','wr20_'),elo=('elo_diff',)).items():
            masks['no_'+group]=np.array([c.startswith(prefixes) for c in columns])
        base_logits=contributions.sum(axis=1).to_numpy()
        w=np.where(val.history_count<5,0,np.minimum(val.history_count/20,1))
        for scenario,mask in masks.items():
            logits=base_logits-contributions.loc[:,mask].sum(axis=1).to_numpy()
            raw=1/(1+np.exp(-logits))
            p=np.clip(baseline(val)*(1-w)+raw*w,.01,.99)
            ablations.append(dict(model='logistic_v3',scenario=scenario,n=len(val),
                                  log_loss=float(loss_rows(val.y,p).mean()),
                                  mean_abs_probability_change=float(np.abs(p-predictions['validation']['logistic_v3']).mean())))
        for name in ('logistic_v3','catboost_v3'):
            base=predictions['validation'][name]
            shrunk=.5+(base-.5)*.5
            ablations.append(dict(model=name,scenario='fixed_half_shrink_to_50',n=len(val),
                                  log_loss=float(loss_rows(val.y,shrunk).mean()),mean_abs_probability_change=float(np.abs(shrunk-base).mean())))
            for pair in PAIRS:
                probe=val.copy()
                for side in ('a','b'):
                    c=f'{pair}_{side}'
                    probe.loc[probe[c].notna(),c]=models[name].features_.medians_[pair]
                p=predict_frame(models[name],probe,RAW_COLUMNS)
                ablations.append(dict(model=name,scenario='neutralize_'+pair,n=len(val),
                                      log_loss=float(loss_rows(val.y,p).mean()),mean_abs_probability_change=float(np.abs(p-base).mean())))
        pd.DataFrame(ablations).to_csv(output/'validation_ablations.csv',index=False)
        cases=val[['id','source_key','start','best_of','history_count','elo_diff','tournament_id']].copy()
        cases['y']=val.y
        for name,p in predictions['validation'].items():
            cases['p_'+name]=p
            cases['ll_'+name]=loss_rows(val.y,p)
        for group,mask in dict(base=['__' not in c for c in columns],bo1=[c.endswith('__bo1') for c in columns],
                               bo5=[c.endswith('__bo5') for c in columns]).items():
            cases['logit_'+group]=contributions.loc[:,mask].sum(axis=1)
        cases.sort_values('ll_logistic_v3',ascending=False).to_csv(output/'validation_cases.csv',index=False)
        swap_error={name:float(np.abs(predictions['validation'][name]+predict_frame(models[name],swap_frame(val,legacy_elo_sentinel=False),RAW_COLUMNS)-1).max())
                    for name in ('logistic_v3','catboost_v3')}
        write_json(output/'summary.json',dict(classifier_fits=0,publishable=False,protocol_sha256=sha(PROTOCOL),
                    python=platform.python_version(),libraries={p:version(p) for p in ('numpy','pandas','scikit-learn','catboost')},
                    reproduced_saved_probabilities=True,logit_reconstruction=True,validation_swap_max=swap_error,
                    train_rows=len(train),engineered_features=len(columns),nonzero_train_columns=int((z!=0).any().sum()),
                    train_matrix_rank=int(np.linalg.matrix_rank(z.to_numpy())),demo=demo_diagnostics(),maps=map_diagnostics(output),
                    counterfactual_scope='validation only; inference ablations are not retrained candidate scores'))

    after={str(p.relative_to(ROOT)):sha(p) for p in set(protected+sources) if p.is_file()}
    if before!=after:
        raise AssertionError('Protected inputs or production changed during research')
    write_json(output/'integrity.json',dict(unchanged=True,checked_files=len(before),sha256=after))
    print(pd.DataFrame(metrics_rows).query("model in ['elo','logistic_v3','catboost_v3']").to_string(index=False))
    print(pd.DataFrame(ablations).to_string(index=False))
    print(f'No fits; unchanged inputs/production; reports: {output}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)


if __name__=='__main__':
    main()

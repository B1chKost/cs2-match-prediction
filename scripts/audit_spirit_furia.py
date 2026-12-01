"""Read-only audit of the frozen Spirit/FURIA baseline challengers. No fitting."""
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from catboost import Pool
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from cs2_predictor.db import Match, Team, ModelRun, RawMatch, Prediction
from cs2_predictor.ingest import normalize, timestamp
from cs2_predictor.comparison import compare_models
from cs2_predictor.features import FeatureState, build_features, baseline, feature_columns
from cs2_predictor.modeling import x, predict_frame, latest_run
from cs2_predictor.tiers import eligible_matches, training_ready


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in v]
    if isinstance(v, np.generic):
        return clean(v.item())
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    return v


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    out = ROOT / 'data' / 'spirit_furia_audit'
    out.mkdir(exist_ok=True)
    original = json.loads((ROOT / 'data/spirit-furia-all-models.json').read_text(encoding='utf-8'))
    at = pd.Timestamp(original['as_of'])
    bundle = ROOT / 'artifacts/challengers' / original['bundle']
    files = list(bundle.rglob('*joblib'))
    db_path = ROOT / 'data/cs2.db'
    engine = create_engine('sqlite://', creator=lambda: sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True))
    with Session(engine) as s:
        s.connection().exec_driver_sql('PRAGMA query_only=ON')
        team_records = list(s.scalars(select(Team)))
        teams = {t.id: t.name for t in team_records}
        stable_teams = {t.id: t.source_key.split(':')[-1] for t in team_records}
        matches = list(s.scalars(select(Match)))
        target = [m for m in matches if {teams[m.team_a], teams[m.team_b]} == {'Spirit', 'FURIA'} and m.start.startswith('2026-11-15')]
        assert len(target) == 1, [(m.id, m.start) for m in target]
        m = target[0]
        prod = latest_run(s, False)
        files.append(Path(prod.artifact))
        before = {str(p.relative_to(ROOT)): sha(p) for p in files}
        logical = lambda: [tuple(row) for row in s.execute(select(Prediction.__table__))]
        predictions_before = logical()
        history = [v for v in eligible_matches(s, False) if training_ready(v, at)]
        frame = build_features(history, [m])
        swapped = SimpleNamespace(**{k: getattr(m, k) for k in ('id','start','end','status','winner','best_of','demo')}, team_a=m.team_b, team_b=m.team_a)
        reverse = build_features(history, [swapped])
        columns = feature_columns(frame)
        assert reverse.elo_diff.iloc[0] == -frame.elo_diff.iloc[0]
        for c in columns:
            if c.endswith('_a'):
                assert np.allclose(reverse[c], frame[c[:-1]+'b'], equal_nan=True)
        state = FeatureState()
        snapshots = {}
        events = [(v.start, 0, v.id, v) for v in history] + [(v.end, 1, v.id, v) for v in history]
        for _, kind, _, v in sorted(events, key=lambda e: e[:3]):
            if kind == 0:
                snapshots[v.id] = (state.ratings[v.team_a], state.ratings[v.team_b])
            else:
                state.update(v, snapshots[v.id])
        state_values, _ = state.features(m)
        np.testing.assert_allclose(pd.DataFrame([state_values])[columns], frame[columns], equal_nan=True)
        raws = list(s.scalars(select(RawMatch)))
        raw_by_key = {}
        for r in raws:
            raw_by_key.setdefault(r.source_key, []).append(r)
        lineage = []
        for v in history:
            rs = raw_by_key.get(v.source_key, [])
            first = min((r.received_at for r in rs), default=None)
            pre = [r for r in rs if pd.Timestamp(r.received_at) <= at]
            lineage.append(dict(id=v.id, source_key=v.source_key, a=teams[v.team_a], b=teams[v.team_b],
                                start=v.start, end=v.end, winner=teams[v.winner], best_of=v.best_of,
                                updated_at=v.updated_at, first_raw_received_at=first, pre_asof_raw_versions=len(pre),
                                result_in_pre_asof_raw=any(r.payload.get('status') == 'finished' and r.payload.get('winner_id') is not None for r in pre)))
        pd.DataFrame(lineage).to_csv(out/'history_lineage.csv', index=False)
        stats = {}
        team_matches = []
        for tid in (m.team_a, m.team_b):
            h = state.history[tid]
            stats[teams[tid]] = dict(team_id=tid, elo=state.ratings[tid], total_matches=len(h), wins=sum(v.win for v in h),
                                   windows={str(n): dict(matches=len(h[-n:]), wins=sum(v.win for v in h[-n:]),
                                      raw_wr=sum(v.win for v in h[-n:])/len(h[-n:]), smoothed_wr=(sum(v.win for v in h[-n:])+1)/(len(h[-n:])+2)) for n in (5,10,20)},
                                   h2h=[dict(end=v.end, win=v.win) for v in h if v.opponent in (m.team_a,m.team_b)],
                                   last_end=h[-1].end, all_features={c:state_values[c] for c in columns if c.endswith('_a' if tid==m.team_a else '_b')})
            for v in history:
                if tid in (v.team_a, v.team_b):
                    team_matches.append(dict(team=teams[tid], id=v.id, source_key=v.source_key, start=v.start, end=v.end,
                                             opponent=teams[v.team_b if v.team_a==tid else v.team_a], win=int(v.winner==tid), best_of=v.best_of))
        pd.DataFrame(team_matches).sort_values(['team','end','id']).to_csv(out/'team_history.csv', index=False)
        report = json.loads((bundle/'report.json').read_text(encoding='utf-8'))
        trainframe = pd.read_csv(bundle/'model_ready.csv', float_precision='round_trip')
        d = lambda c: pd.to_datetime(trainframe[c], utc=True, format='ISO8601')
        val_start, test_start = pd.Timestamp(report['validation_start']), pd.Timestamp(report['test_start'])
        splits = {'train': trainframe[(d('start') < val_start) & (d('end') < val_start)],
                  'validation': trainframe[(d('start') >= val_start) & (d('end') < test_start)],
                  'test': trainframe[d('start') >= test_start], 'refit': trainframe}
        result = dict(as_of=at, bundle=original['bundle'], match={k:getattr(m,k) for k in ('id','source_key','team_a','team_b','start','end','status','winner','best_of','updated_at')},
                      teams=stats, frame=frame.to_dict('records'), swapped_frame=reverse.to_dict('records'),
                      production_id=prod.id, cutoff=report['cutoff'], split_boundaries={k:report[k] for k in ('window_start','validation_start','test_start')},
                      splits={k:dict(n=len(v), best_of=v.best_of.value_counts(dropna=False).to_dict(), y=v.y.value_counts().to_dict()) for k,v in splits.items()},
                      elo=dict(p=float(baseline(frame)[0]), swapped_p=float(baseline(reverse)[0])), models={})
        result['comparison_route'] = compare_models(s,m,at)
        for new, old in zip(result['comparison_route']['rows'],original['rows']):
            assert new['probability_a'] == old['probability_a']
        result['split_details'] = {k:{str(bo):dict(n=len(g), wins_a=int(g.y.sum()), rate_a=float(g.y.mean())) for bo,g in v.groupby('best_of')} for k,v in splits.items()}
        assigned = set().union(*(set(v.id) for k,v in splits.items() if k!='refit'))
        result['split_unassigned'] = trainframe[~trainframe.id.isin(assigned)].to_dict('records')
        cutoff = pd.Timestamp(report['cutoff'])
        train_ids = set(trainframe.id)
        result['training_availability'] = dict(
            model_runs=[dict(id=r.id,created_at=r.created_at,trained_until=r.trained_until) for r in s.scalars(select(ModelRun)) if r.id.startswith(original['bundle']) or r.id==prod.id],
            normalized_updated_after_cutoff=sum(pd.Timestamp(v.updated_at)>cutoff for v in matches if v.id in train_ids),
            no_raw_before_cutoff=sum(not any(pd.Timestamp(r.received_at)<cutoff for r in raw_by_key.get(v.source_key,[])) for v in matches if v.id in train_ids))
        mismatch=[]
        for v in history:
            r=max((r for r in raw_by_key[v.source_key] if pd.Timestamp(r.received_at)<=at), key=lambda r:r.id)
            n=normalize(r.payload,'pandascore')
            expected=dict(team_a_id=stable_teams[v.team_a],team_b_id=stable_teams[v.team_b],winner_id=stable_teams[v.winner],
                          start=v.start,end=v.end,status=v.status,best_of=v.best_of)
            got={k:str(n[k]) if k.endswith('_id') else timestamp(n[k]) if k in ('start','end') else n[k] for k in expected}
            if expected!=got:
                mismatch.append(dict(id=v.id,expected=expected,got=got))
        result['normalized_vs_latest_pre_asof_raw_mismatch']=mismatch
        checks = []
        for stage in ('refit','evaluation'):
            sample = splits['refit' if stage=='refit' else 'train']
            for name in ('logistic','catboost'):
                artifact = joblib.load(bundle/stage/f'{name}.joblib')
                model, pipe, cols = artifact['model'], artifact['pipeline'], artifact['columns']
                assert cols == columns == list(sample[cols].columns)
                assert list(model.feature_names_in_ if name=='logistic' else model.feature_names_) == cols
                assert artifact['preprocessing']['feature_order'] == cols
                raw = frame[cols]
                filled = x(frame,cols)
                p = float(pipe.predict_proba(raw)[0,1])
                rp = float(pipe.predict_proba(reverse[cols])[0,1])
                np.testing.assert_array_equal(pipe.predict_proba(raw), model.predict_proba(filled))
                # In-memory serialization leaves saved artifacts untouched.
                memory = io.BytesIO()
                joblib.dump(artifact,memory)
                memory.seek(0)
                restored = joblib.load(memory)
                probes = pd.concat([sample[cols], raw, reverse[cols]], ignore_index=True)
                np.testing.assert_array_equal(pipe.predict_proba(probes), restored['pipeline'].predict_proba(probes))
                clf = model.steps[-1][1] if name=='logistic' else model
                assert list(clf.classes_) == [0,1]
                features = []
                processed = filled.to_numpy()[0]
                contribution, coefficients, scaler_means, scaler_scales = [None]*4
                extra = {}
                if name == 'logistic':
                    imputer, scaler = model.steps[0][1], model.steps[1][1]
                    imputed = imputer.transform(filled)
                    np.testing.assert_array_equal(imputed,filled.to_numpy())
                    # Confirm scaler was fitted on the advertised training snapshot.
                    np.testing.assert_allclose(scaler.mean_,x(sample,cols).mean().to_numpy(),atol=1e-10)
                    np.testing.assert_allclose(scaler.scale_,x(sample,cols).std(ddof=0).to_numpy(),atol=1e-10)
                    processed = scaler.transform(imputed)[0]
                    coefficients = clf.coef_[0]
                    contribution = processed * coefficients
                    scaler_means, scaler_scales = scaler.mean_, scaler.scale_
                    intercept = float(clf.intercept_[0])
                    logit = float(intercept + contribution.sum())
                    extra = dict(intercept=intercept, logit=logit, reconstructed_p=1/(1+np.exp(-logit)),
                                 imputer_statistics=imputer.statistics_, missing_indicator_features=imputer.indicator_.features_,
                                 feature_names_in=getattr(model,'feature_names_in_',[]))
                    extra['effective_raw_coefficients'] = dict(zip(cols, coefficients/scaler.scale_))
                else:
                    shap = model.get_feature_importance(Pool(filled), type='ShapValues')[0]
                    contribution = shap[:-1]
                    intercept = float(shap[-1])
                    logit = float(intercept+sum(contribution))
                    np.testing.assert_allclose(logit, model.predict(filled, prediction_type='RawFormulaVal')[0], atol=1e-12)
                    extra = dict(shap_base=intercept, logit=logit, reconstructed_p=1/(1+np.exp(-logit)), feature_names_in=model.feature_names_)
                for i,c in enumerate(cols):
                    valid = sample[c].dropna()
                    sentinel = sample[c].fillna(-999.)
                    val = float(raw[c].iloc[0])
                    features.append(dict(feature=c, raw=val, filled=filled[c].iloc[0], processed=processed[i],
                                         coefficient=coefficients[i] if coefficients is not None else None,
                                         contribution=contribution[i], mean=scaler_means[i] if scaler_means is not None else None,
                                         scale=scaler_scales[i] if scaler_scales is not None else None,
                                         missing_train=int(sample[c].isna().sum()), sentinel_train=int((sentinel==-999).sum()),
                                         train_min=valid.min(), train_max=valid.max(), train_q01=valid.quantile(.01), train_q99=valid.quantile(.99),
                                         percentile=float((valid<=val).mean()) if np.isfinite(val) else None,
                                         outside_range=bool(np.isfinite(val) and (val<valid.min() or val>valid.max()))))
                pd.DataFrame(features).to_csv(out/f'{stage}_{name}_features.csv', index=False)
                bos = {}
                for bo in (1,3,5):
                    probe = frame.copy()
                    probe['best_of']=bo
                    rev_probe=reverse.copy()
                    rev_probe['best_of']=bo
                    bos[bo]=dict(p_a=float(pipe.predict_proba(probe[cols])[0,1]), p_swapped=float(pipe.predict_proba(rev_probe[cols])[0,1]), elo=float(baseline(probe)[0]))
                result['models'][stage+'_'+name]=dict(p_a=p, p_swapped=rp, swap_residual=p+rp-1,
                        production_route=float(predict_frame(model,frame,cols)[0]), classes=clf.classes_, columns=cols,
                        parameters=str(model.get_params()), metadata=artifact['metadata'], libraries=artifact['libraries'],
                        features=features, best_of=bos, roundtrip_exact=True, **extra)
                np.testing.assert_allclose(extra['reconstructed_p'],p,rtol=0,atol=1e-12)
                checks.append(f'{stage}/{name}: schema, classes, raw/pipeline, serialization and attribution assertions passed')
        raw_times=[pd.Timestamp(r.received_at) for r in raws]
        result['lineage']=dict(history_rows=len(history), earliest_start=min(v.start for v in history),
               latest_end=max(v.end for v in history), all_end_before_asof=all(pd.Timestamp(v.end)<at for v in history),
               updated_after_asof=sum(pd.Timestamp(v.updated_at)>at for v in history),
               no_pre_asof_raw=sum(v['pre_asof_raw_versions']==0 for v in lineage),
               without_result_in_pre_asof_raw=sum(not v['result_in_pre_asof_raw'] for v in lineage),
               raw_received_max=max(raw_times),
               excluded_finished_after_asof=[dict(id=v.id,end=v.end) for v in matches if v.status=='finished' and v.end and pd.Timestamp(v.end)>=at])
        result['integrity']=dict(artifacts_unchanged=before=={str(p.relative_to(ROOT)):sha(p) for p in files},
                                 predictions_unchanged=predictions_before==logical(), sha256=before,
                                 database_query_only=True, checks=checks)
        assert result['integrity']['artifacts_unchanged'] and result['integrity']['predictions_unchanged']
        (out/'audit.json').write_text(json.dumps(clean(result),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps(clean({k:result[k] for k in ('match','splits','elo','lineage','integrity')}),ensure_ascii=False,indent=2))
        print(json.dumps(clean({k:{kk:vv for kk,vv in v.items() if kk in ('p_a','p_swapped','swap_residual','intercept','shap_base','logit','best_of','missing_indicator_features')} for k,v in result['models'].items()}),indent=2))


if __name__ == '__main__':
    run()

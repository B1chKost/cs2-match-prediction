"""Small experimental run. Fixed protocol; no production registration or tuning."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score

from .maps import SCHEMA, SCHEMAS, MapBaseline, make_dataset, temporal_split, instant,combined_features,name_key,map_specialization_features
from .map_data import load_sources, sha_file, enrich_player_history,read_tables,repair_confirmed_history

SIGNED = ['elo_diff','form_diff','map_wr_diff','history_diff','map_count_diff','rest_diff','wr30_diff','wr90_diff','wr180_diff']
BASE_SIGNED=['elo_diff']+['panda_'+k+'_diff' for k in ('wr5','wr10','wr20','count30','rest','h2h','opp_strength','history')]
MAP_SIGNED=['map_wr_diff','map_count_diff','wr30_diff','wr90_diff','wr180_diff']
EVENT_SIGNED=[name+suffix for name in ('round_share','ct_win','t_win','fullbuy_win','adr','opening','trade') for suffix in ('_diff','_coverage_diff')]
FEATURE_SETS={'A':BASE_SIGNED,'B':BASE_SIGNED+MAP_SIGNED,'C':BASE_SIGNED+MAP_SIGNED+EVENT_SIGNED,'legacy':SIGNED}
WF_STRENGTH=['map_elo_diff','map_opponent_elo_diff','map_residual_diff']
WF_DECAY=['map_decay_wr_diff','map_decay_residual_diff','map_effective_n_diff']
FEATURE_SETS.update(WF_smooth=FEATURE_SETS['B']+['map_smooth_diff'],
                    WF_strength=FEATURE_SETS['B']+WF_STRENGTH,
                    WF_decay=FEATURE_SETS['B']+WF_DECAY,
                    WF_all=FEATURE_SETS['B']+['map_smooth_diff']+WF_STRENGTH+WF_DECAY)


def available_training_rows(rows, cutoff):
    return [r for r in rows if r.get('available_at') and instant(r['available_at'])<instant(cutoff)]


def fit_kinds(rows, test_series, availability_mode):
    informative=sum(bool(r['features']['history_a'] or r['features']['history_b']) for r in rows)
    if informative<40 or test_series<10 or len({r['team_a_win'] for r in rows})!=2:
        return []
    # Small exploratory LR is useful in research; the strict gate is unchanged.
    # Declared before model evaluation; no threshold/hyperparameter search.
    if len(rows)>=100:return ['logistic','catboost']
    return ['logistic'] if availability_mode=='historical-backtest' and len(rows)>=40 else []


def metric(y,p):
    if not len(y):return None
    bins=[]
    for lo in np.linspace(0,.8,5):
        mask=(p>=lo)&((p<lo+.2) if lo<.8 else (p<=1))
        if mask.any():bins.append(dict(n=int(mask.sum()),predicted=float(p[mask].mean()),observed=float(y[mask].mean())))
    return dict(n=len(y),log_loss=float(log_loss(y,p,labels=[0,1])),brier=float(brier_score_loss(y,p)),
                accuracy=float(accuracy_score(y,p>=.5)),calibration=bins)


def deduplicated_columns(rows,columns):
    """Exact equality on train only, preserving the first declared column."""
    signatures={};kept=[];dropped={}
    for key in columns:
        values=tuple(None if r['features'].get(key) is None or np.isnan(r['features'][key]) else r['features'][key] for r in rows)
        if values in signatures:dropped[key]=signatures[values]
        else:signatures[values]=key;kept.append(key)
    return kept,dropped


class CalibratedMapElo:
    """Train-map-only Platt slope for PandaScore Elo; zero intercept for swap."""
    def fit(self,rows):
        from sklearn.linear_model import LogisticRegression
        x=self.logits(rows);y=np.array([r['team_a_win'] for r in rows])
        fit=LogisticRegression(C=1.,fit_intercept=False,solver='lbfgs',max_iter=300,random_state=42)
        fit.fit(np.r_[x,-x][:,None],np.r_[y,1-y])
        self.slope=max(0.,float(fit.coef_[0,0]))
        return self

    @staticmethod
    def logits(rows):
        return np.array([r['features'].get('elo_diff') or 0. for r in rows])*np.log(10)/400

    def predict(self,rows):
        return 1/(1+np.exp(-np.clip(self.slope*self.logits(rows),-30,30)))


class SymmetricMapModel:
    """Antisymmetric features, train-only missing imputation, mirrored fit/inference."""
    def __init__(self,kind='logistic',feature_set='legacy',params=None,deduplicate=False):
        self.kind=kind;self.feature_set=feature_set;self.params=params or {}
        self.deduplicate=deduplicate

    def matrix(self,rows):
        columns=getattr(self,'input_columns',FEATURE_SETS[getattr(self,'feature_set','legacy')])
        x=np.array([[r['features'].get(k) if r['features'].get(k) is not None else np.nan for k in columns] for r in rows],float)
        # Map-specific interactions permit specialization without a team-A intercept.
        x=np.nan_to_num(x,nan=0.)
        interactions=[x*(np.array([r['map_name']==m for r in rows])[:,None]) for m in self.maps]
        return np.hstack([x,*interactions])

    def fit(self,rows):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from catboost import CatBoostClassifier
        self.schema=rows[0].get('schema',SCHEMA)
        self.maps=sorted({r['map_name'] for r in rows})
        if getattr(self,'deduplicate',False):
            self.input_columns,self.dropped_columns=deduplicated_columns(rows,FEATURE_SETS[self.feature_set])
        x=self.matrix(rows);y=np.array([r['team_a_win'] for r in rows])
        x=np.vstack([x,-x]);y=np.r_[y,1-y]
        self.scale=StandardScaler().fit(x)
        config=dict(iterations=60,depth=3,learning_rate=.05,thread_count=2,random_seed=42,verbose=False,allow_writing_files=False)
        config.update(getattr(self,'params',{}))
        self.estimator=(LogisticRegression(C=.2,fit_intercept=False,max_iter=300,random_state=42) if self.kind=='logistic'
                        else CatBoostClassifier(**config))
        self.estimator.fit(self.scale.transform(x),y)
        return self

    def predict(self,rows):
        if any(r.get('schema',self.schema)!=self.schema for r in rows):
            raise ValueError('Incompatible availability schema')
        x=self.matrix(rows)
        a=self.estimator.predict_proba(self.scale.transform(x))[:,1]
        b=self.estimator.predict_proba(self.scale.transform(-x))[:,1]
        return np.clip((a+1-b)/2,1e-6,1-1e-6)


def predict_maps(team_a,team_b,prediction_time,artifact_dir='reports/map_result_v1/unified',pool=None,data=None,model=None):
    """Conditional map win probabilities from an explicitly fitted experiment."""
    import joblib
    directory=Path(artifact_dir)
    if data is None:data=json.loads((directory/'bundle.json').read_text(encoding='utf-8'))
    fit_cutoff=getattr(model,'fit_cutoff',None)
    if model is None:
        model=joblib.load(directory/'selected_model.joblib')
        fit_cutoff=json.loads((directory/'report.json').read_text(encoding='utf-8')).get('fit_cutoff')
    if fit_cutoff and instant(prediction_time)<instant(fit_cutoff):
        raise ValueError('Prediction precedes model training cutoff')
    def resolve(value):
        ids={r[key] for r in [*data['records'],*data.get('fixtures',[])] for key in ('team_a','team_b') if r[key]==value or name_key(r.get(key+'_name',''))==name_key(value)}
        ids.update(r[key] for r in data['history'] for key in ('team_a','team_b') if r[key]==value)
        if value in data.get('teams',{}) and data['teams'][value].get('canonical'):ids.add(data['teams'][value]['canonical'])
        if len(ids)!=1:raise ValueError('Unknown or ambiguous team: '+value)
        return next(iter(ids))
    a,b=resolve(team_a),resolve(team_b)
    if a==b:raise ValueError('Require distinct teams')
    supported=sorted(model.maps)
    past=[s for s in data.get('series',[]) if instant(s['start'])<=instant(prediction_time)]
    observed=supported
    if past:
        latest=max(past,key=lambda s:instant(s['start']))
        ids={s['id'] for s in past if s['event']==latest['event']}
        observed=sorted({m['map_name'] for m in data.get('map_catalog',[]) if m['series_id'] in ids}&set(supported)) or supported
    selected=pool if pool is not None else observed
    if any(m not in supported for m in selected):raise ValueError('Unsupported map')
    targets=[dict(series_id='prediction:'+prediction_time,start=prediction_time,team_a=a,team_b=b,map_name=m,best_of=None) for m in selected]
    rows=[{**r,'features':combined_features(r,data['history']),'schema':model.schema} for r in targets]
    if getattr(model,'feature_set','legacy').startswith('WF_'):
        for row in rows:row['features'].update(map_specialization_features(row,data['history']))
    probabilities=model.predict(rows)
    return [dict(map_name=r['map_name'],team_a=float(p),team_b=float(1-p),
                 history_a=r['features']['panda_history_a'],history_b=r['features']['panda_history_b'],
                 map_count_a=r['features']['map_count_a'],map_count_b=r['features']['map_count_b'],factors=r['features']) for r,p in zip(rows,probabilities)]


def run(output, staging='reports/rlin_180/staging.sqlite', pandascore='data/cs2.db',
        processing='reports/rlin_180/processing_manifest.json', availability_mode='strict',label_qc='full-event',bundle=None):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    protected=[Path('data/cs2.db'),*Path('artifacts').rglob('*.joblib')]
    before={str(p):sha_file(p) for p in protected if p.is_file()}
    data=json.loads(Path(bundle).read_text(encoding='utf-8')) if bundle else load_sources(staging,pandascore,processing,availability_mode=availability_mode,label_qc=label_qc)
    if data['availability_mode']!=availability_mode or data.get('label_qc','full-event')!=label_qc:raise ValueError('Bundle mode/profile mismatch')
    if label_qc=='map-result':data=enrich_player_history(data,staging,processing)
    rows=make_dataset(data['records'],data['history'],availability_mode=availability_mode,combined=label_qc=='map-result')
    if label_qc=='map-result':
        # Reuse previously declared calendar boundaries; no split search on scores.
        vb,tb=map(instant,('2026-10-15T15:10:00Z','2026-10-26T00:00:00Z'))
        splits=dict(train=[r for r in rows if instant(r['start'])<vb],validation=[r for r in rows if vb<=instant(r['start'])<tb],test=[r for r in rows if instant(r['start'])>=tb])
    else:splits=temporal_split(rows)
    fit_cutoff=min((r['start'] for r in splits['validation']),default=datetime.now(timezone.utc).isoformat())
    fit_rows=available_training_rows(splits['train'],fit_cutoff)
    def write(name,obj):
        (out/name).write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False),encoding='utf-8')
    write('bundle.json',data)
    write('dataset.json',rows)
    pd.DataFrame([{**{k:v for k,v in r.items() if k not in ('features','events','round_score')},**r['features']} for r in rows]).to_csv(out/'dataset.csv',index=False)
    control=MapBaseline()
    report=dict(schema=rows[0]['schema'] if rows else SCHEMAS[availability_mode],availability_mode=availability_mode,label_qc=label_qc,
                availability_assumption=('recorded_completion_or_statistics_ready_timestamp; 48h assumed delay only when neither exists' if label_qc=='map-result' else 'statistics_available_after_matched_series_end') if availability_mode=='historical-backtest' else None,
                historical_availability_verified=False,created_at=datetime.now(timezone.utc).isoformat(),counts=data['counts'],
                feature_count=len(rows[0]['features']) if rows else 0,map_coverage=dict(Counter(r['map_name'] for r in rows)),
                team_coverage=dict(Counter(t for r in rows for t in (r['team_a'],r['team_b']))),
                history_range=[min((r['start'] for r in rows),default=None),max((r['start'] for r in rows),default=None)],
                splits={k:dict(n=len(v),series=len({r['series_id'] for r in v}),start=min((r['start'] for r in v),default=None),end=max((r['start'] for r in v),default=None)) for k,v in splits.items()},
                informative_train_rows=sum(bool(r['features']['history_a'] or r['features']['history_b']) for r in fit_rows),
                labels_available_at_fit=len(fit_rows),fit_cutoff=fit_cutoff,
                models={},publishable=False,holdout='retrospective diagnostic; future independent evaluation required',
                missing_metrics=['CT/T, damage, economy, openings, trades, grenades and player aggregates excluded until historical availability and roster input are established'],
                example=rows[0] if rows else None)
    write('baseline_model.json',dict(schema=SCHEMAS[availability_mode],kind='fixed_map_rating',fitted=False,experimental=True,
                                     rating_k=20,rating_scale=400,map_wr_weight=2,map_prior_count=4))
    for k,v in splits.items():
        y=np.array([r['team_a_win'] for r in v]);p=np.array([control.predict(r['features']) for r in v])
        report['models'][k]=dict(fixed_map_rating=metric(y,p),constant_05=metric(y,np.full(len(v),.5)))
    kinds=fit_kinds(fit_rows,report['splits']['test']['series'],availability_mode)
    report['classifier_training_performed']=bool(kinds)
    report['trained_kinds']=kinds
    report['fit_policy']='Strict: >=100 available rows; research: exploratory LR >=40 available rows, CatBoost >=100; both: >=40 informative rows, two classes, >=10 test series.'
    report['fit_series']=len({r['series_id'] for r in fit_rows})
    if label_qc=='map-result':
        report['qc_levels']={level:sum(q[level]['passed'] for q in data['qc_assessments']) for level in ('map_result','round_stats','full_event')}
        report['qc_reasons']={level:dict(Counter(x for q in data['qc_assessments'] for x in q[level]['reasons'])) for level in ('map_result','round_stats','full_event')}
        report['availability_sources']=dict(Counter(r.get('availability_source','strict_observation') for r in rows))
        report['history_coverage']={k:dict(with_history=sum(bool(r['features']['history_a'] or r['features']['history_b'] or r['features'].get('panda_history_a') or r['features'].get('panda_history_b')) for r in v),with_map_history=sum(bool(r['features']['map_count_a'] or r['features']['map_count_b']) for r in v)) for k,v in splits.items()}
        report['feature_coverage']={key:dict(filled=sum(r['features'].get(key) is not None for r in rows),rows=len(rows),definition='PandaScore FeatureState difference' if key in BASE_SIGNED else 'prior-map smoothed win-rate/count' if key in MAP_SIGNED else 'sample-weighted previous-map aggregate or coverage difference',missing='neutral signed contrast 0 at model input; missingness retained in dataset and coverage counters') for key in FEATURE_SETS['C']}
        write('qc_maps.json',data['qc_assessments'])
    if kinds:
        import joblib
        candidates={}
        for feature_set in (('A','B','C') if label_qc=='map-result' else ('legacy',)):
            for kind in kinds:
                key=kind if feature_set=='legacy' else feature_set+'_'+kind
                model=SymmetricMapModel(kind,feature_set).fit(fit_rows)
                model.fit_cutoff=fit_cutoff
                joblib.dump(model,out/(key+'.joblib'))
                for split in ('validation','test'):
                    v=splits[split]
                    report['models'][split][key]=metric(np.array([r['team_a_win'] for r in v]),model.predict(v)) if v else None
                candidates[key]=model
        if label_qc=='map-result':
            best=min(candidates,key=lambda k:report['models']['validation'][k]['log_loss'])
            joblib.dump(candidates[best],out/'selected_model.joblib')
            report['selected_model']=best;report['selection_rule']='minimum validation log_loss among six fixed fitted candidates; test not used'
            selected=candidates[best]
            importance=(selected.estimator.feature_importances_ if selected.kind=='catboost' else np.abs(selected.estimator.coef_[0]))
            columns=FEATURE_SETS[selected.feature_set]
            feature_names=columns+[m+':'+col for m in selected.maps for col in columns]
            report['selected_feature_importance']=sorted([dict(feature=feature_names[i],value=float(v)) for i,v in enumerate(importance)],key=lambda x:-x['value'])[:15]
        if 'catboost' not in kinds:
            report['catboost_blocker']='Fewer than 100 train maps with labels available at fit cutoff; only compact exploratory LR fitted.'
    else:
        report['training_blocker']='Insufficient pre-series available history: require >=40 informative train rows, >=100 train maps, >=10 test series and two train classes. No assumed historical publication dates.'
    report['production_unchanged']=before=={str(p):sha_file(p) for p in protected if p.is_file()}
    write('report.json',report)
    assert report['production_unchanged']
    return report


def walk_forward_splits(rows,boundaries):
    """Expanding windows, completion/availability purge, untouched future excluded."""
    times=list(map(instant,boundaries))
    if times!=sorted(set(times)):raise ValueError('Require increasing UTC boundaries')
    groups={}
    for r in rows:
        at=instant(r['start'])
        if r['series_id'] in groups and groups[r['series_id']]!=at:raise ValueError('Inconsistent series start')
        groups[r['series_id']]=at
    folds=[]
    for start,end in zip(times,times[1:]):
        train=[r for r in rows if instant(r['start'])<start and r.get('available_at') and r.get('ended_at')
               and instant(r['available_at'])<start and instant(r['ended_at'])<start]
        validation=[r for r in rows if start<=instant(r['start'])<end and r.get('available_at') and r.get('ended_at')
                    and instant(r['available_at'])<end and instant(r['ended_at'])<end]
        folds.append(dict(start=start.isoformat(),end=end.isoformat(),train=train,validation=validation))
    return folds


def walk_forward_run(output,bundle='reports/map_result_v1/unified/bundle.json'):
    """One bounded validation experiment, using existing models and frozen rows."""
    import joblib
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    bundle=Path(bundle);source=bundle.parent
    data=json.loads(bundle.read_text(encoding='utf-8'))
    frozen=json.loads((source/'dataset.json').read_text(encoding='utf-8'))
    exclusion=instant('2026-10-26T00:00:00Z')
    boundaries=['2026-06-15T00:00:00Z','2026-07-15T00:00:00Z','2026-08-15T00:00:00Z','2026-09-15T00:00:00Z','2026-10-26T00:00:00Z']
    # Test labels are never passed to fit, metric or candidate selection.
    development=[r for r in frozen if instant(r['start'])<exclusion]
    history=[h for h in data['history'] if instant(h['start'])<exclusion and h.get('available_at') and instant(h['available_at'])<exclusion]
    protected=[Path('data/cs2.db'),*Path('artifacts').rglob('*.joblib'),*source.glob('*.joblib'),Path('app/maps_ui.py')]
    before={str(p):sha_file(p) for p in protected if p.is_file()}
    def write(name,obj):
        (out/name).write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False),encoding='utf-8')
    specifications=[dict(name=x,feature_set=x,params={}) for x in ('A','B','C','WF_smooth','WF_strength','WF_decay','WF_all')]
    specifications += [dict(name='WF_all_depth2_l2_10',feature_set='WF_all',params={'depth':2,'l2_leaf_reg':10}),
                       dict(name='WF_all_depth3_l2_10',feature_set='WF_all',params={'depth':3,'l2_leaf_reg':10})]
    write('protocol.json',dict(specifications=specifications,boundaries=boundaries,fold_fit_budget=36,final_refit_budget=1,
          half_life_days=60,prior_count=10,map_elo_k=20,selection='lowest unweighted mean fold validation log_loss',
          excluded_test_start=exclusion.isoformat(),excluded_test_ids=[r['id'] for r in frozen if instant(r['start'])>=exclusion],
          test_labels_used=False,test_metrics_computed=False,input_sha256=sha_file(bundle)))
    # Diagnose the 43 original columns, including held-out covariates, never labels.
    partitions={'original_train':[r for r in development if instant(r['start'])<instant('2026-10-15T15:10:00Z')],
                'original_validation':[r for r in development if instant(r['start'])>=instant('2026-10-15T15:10:00Z')],
                'exposed_test_covariates_only':[r for r in frozen if instant(r['start'])>=exclusion]}
    def distribution(rows,key):
        observed=np.array([r['features'][key] for r in rows if r['features'].get(key) is not None],float)
        finite=observed[np.isfinite(observed)]
        return dict(rows=len(rows),filled=len(finite),missing=len(rows)-len(observed),nonfinite=int((~np.isfinite(observed)).sum()),
                    missing_fraction=(len(rows)-len(observed))/len(rows) if rows else None,
                    unique=len(set(finite)),zero_fraction=float(np.mean(finite==0)) if len(finite) else None,
                    mean=float(finite.mean()) if len(finite) else None,std=float(finite.std()) if len(finite) else None,
                    quantiles=dict(zip(('min','q25','median','q75','q95','max'),map(float,np.quantile(finite,[0,.25,.5,.75,.95,1])))) if len(finite) else None)
    diagnostics={key:{group:distribution(rs,key) for group,rs in partitions.items()} for key in sorted(frozen[0]['features'])}
    original=joblib.load(source/'C_catboost.joblib')
    columns=FEATURE_SETS['C'];names=columns+[m+':'+key for m in original.maps for key in columns]
    importance=Counter()
    for key,value in zip(names,original.estimator.feature_importances_):importance[key.split(':')[-1]]+=float(value)
    write('diagnostics.json',dict(features=diagnostics,original_C_importance=dict(importance.most_common()),
          unused_in_ABC=sorted(set(diagnostics)-set(FEATURE_SETS['C'])),
          event_observations={metric:dict(maps=sum(any(v.get(metric,{}).get('n',0)>0 for v in h.get('aggregates',{}).values()) for h in history),
                     samples=sum(v.get(metric,{}).get('n',0) for h in history for v in h.get('aggregates',{}).values()))
                     for metric in ('round_share','ct_win','t_win','fullbuy_win','adr','opening','trade')},
          test_covariates_only=True))
    rows=[{**r,'features':{**r['features'],**map_specialization_features(r,history)},
           'schema':r['schema']+'-wf-v1'} for r in development]
    folds=walk_forward_splits(rows,boundaries)
    scores={spec['name']:[] for spec in specifications};scores.update(constant_05=[],rating=[])
    predictions=[];fold_info=[]
    for i,fold in enumerate(folds):
        tr,va=fold['train'],fold['validation']
        if not tr or not va or len({r['team_a_win'] for r in tr})!=2:raise ValueError('Fold lacks usable data/classes')
        assert not {r['series_id'] for r in tr}&{r['series_id'] for r in va}
        y=np.array([r['team_a_win'] for r in va])
        scores['constant_05'].append(metric(y,np.full(len(y),.5)))
        scores['rating'].append(metric(y,np.array([MapBaseline().predict(r['features']) for r in va])))
        for spec in specifications:
            model=SymmetricMapModel('catboost',spec['feature_set'],spec['params']).fit(tr)
            p=model.predict(va);scores[spec['name']].append(metric(y,p))
            predictions.extend(dict(fold=i,model=spec['name'],map_id=r['id'],series_id=r['series_id'],y=int(label),p=float(prob)) for r,label,prob in zip(va,y,p))
        fold_info.append(dict(start=fold['start'],end=fold['end'],train_maps=len(tr),train_series=len({r['series_id'] for r in tr}),
            validation_maps=len(va),validation_series=len({r['series_id'] for r in va}),train_ids=[r['id'] for r in tr],validation_ids=[r['id'] for r in va],
            event_filled={key:dict(train=sum(r['features'].get(key) is not None for r in tr),validation=sum(r['features'].get(key) is not None for r in va))
                          for key in ('adr_diff','opening_diff','trade_diff','ct_win_diff')}))
        print('Completed fold '+str(i+1)+'/'+str(len(folds))+' train='+str(len(tr))+' validation='+str(len(va)),flush=True)
    summary={}
    for name,values in scores.items():
        summary[name]=dict(mean_log_loss=float(np.mean([x['log_loss'] for x in values])),
             std_log_loss=float(np.std([x['log_loss'] for x in values],ddof=1)),
             min_log_loss=min(x['log_loss'] for x in values),max_log_loss=max(x['log_loss'] for x in values),
             mean_brier=float(np.mean([x['brier'] for x in values])),std_brier=float(np.std([x['brier'] for x in values],ddof=1)),
             weighted_log_loss=sum(x['log_loss']*x['n'] for x in values)/sum(x['n'] for x in values),folds=values)
    best=min(specifications,key=lambda spec:summary[spec['name']]['mean_log_loss'])
    fit=available_training_rows([r for r in rows if instant(r['start'])<exclusion],exclusion.isoformat())
    candidate=SymmetricMapModel('catboost',best['feature_set'],best['params']).fit(fit);candidate.fit_cutoff=exclusion.isoformat()
    joblib.dump(candidate,out/'candidate.joblib')
    restored=joblib.load(out/'candidate.joblib');probe=folds[-1]['validation'][:5]
    assert np.array_equal(candidate.predict(probe),restored.predict(probe))
    swapped=[{**r,'features':{k:(-v if v is not None else None) for k,v in r['features'].items()}} for r in probe]
    swap_error=float(np.max(np.abs(candidate.predict(probe)+candidate.predict(swapped)-1)))
    assert swap_error<1e-12
    after={str(p):sha_file(p) for p in protected if p.is_file()};assert before==after
    report=dict(summary=summary,selected=best,folds=fold_info,fit_maps=len(fit),fit_series=len({r['series_id'] for r in fit}),
        fit_cutoff=exclusion.isoformat(),schema=candidate.schema,test_evaluation_performed=False,
        selection_is_optimistic='same walk-forward folds used for model selection; future independent assessment required',
        fold_fit_count=36,final_refit_count=1,production_and_original_artifacts_unchanged=True,swap_error=swap_error,publishable=False)
    write('report.json',report);write('validation_predictions.json',predictions);write('development_dataset.json',rows)
    return report


def elo_audit_run(output,bundle='reports/map_result_v1/unified/bundle.json',pandascore='data/cs2.db'):
    """Fixed A/B comparison after confirmed ID repair; no C, search or selection."""
    import joblib
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    source=Path(bundle).parent
    original=json.loads(Path(bundle).read_text(encoding='utf-8'))
    frozen=json.loads((source/'dataset.json').read_text(encoding='utf-8'))
    old_report=json.loads((source/'report.json').read_text(encoding='utf-8'))
    boundaries=['2026-06-15T00:00:00Z','2026-07-15T00:00:00Z','2026-08-15T00:00:00Z','2026-09-15T00:00:00Z','2026-10-26T00:00:00Z']
    exclusion=instant(boundaries[-1])
    protected=[Path(pandascore),Path('reports/rlin_180/staging.sqlite'),Path('reports/rlin_180/processing_manifest.json'),
        Path('reports/rlin_180/processing_config.json'),Path('app/maps_ui.py'),*Path('artifacts').rglob('*.joblib'),
        *source.glob('*'),Path('reports/map_walkforward_v1/run/candidate.joblib')]
    before={str(p):sha_file(p) for p in protected if p.is_file()}
    def write(name,obj):
        (out/name).write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False),encoding='utf-8')
    write('protocol.json',dict(boundaries=boundaries,catboost_fits=8,elo_calibrations=4,final_refits=0,
        catboost=dict(iterations=60,depth=3,learning_rate=.05,l2_leaf_reg=3,seed=42),
        elo_calibration='logistic slope on train map labels only, zero intercept, fixed C=1, nonnegative slope',
        old_test_excluded=True,selection=False,search=False,event_fits=0,deduplication='per-fold train only',
        availability='research historical-backtest; recorded completion or documented 48h delay, same-series excluded',
        source_hashes=before))
    raw={}
    for r in sorted(read_tables(pandascore,['raw_matches'])['raw_matches'],key=lambda r:r['id']):
        if r['source_key'].startswith('pandascore:'):raw[r['source_key']]=json.loads(r['payload'])
    data,audit=repair_confirmed_history(original,raw,cutoff=boundaries[-1]);write('mapping_evidence.json',audit)
    print('Confirmed mappings: '+str(sum(v['accepted'] for v in audit.values())),flush=True)
    rows=[]
    for r in frozen:
        if instant(r['start'])>=exclusion:continue
        rows.append({**r,'features':combined_features(r,data['history'])})
        if len(rows)%100==0:print('Recomputed history '+str(len(rows)),flush=True)
    fit_ids={r['id'] for r in available_training_rows([r for r in frozen if instant(r['start'])<instant(old_report['fit_cutoff'])],old_report['fit_cutoff'])}
    old_fit=[r for r in frozen if r['id'] in fit_ids];new_fit=[r for r in rows if r['id'] in fit_ids]
    def cold(rs):return sum(not r['features']['panda_history_a'] or not r['features']['panda_history_b'] for r in rs)
    inverse={v['canonical']:key for key,v in data['teams'].items() if v.get('canonical')}
    missing=[]
    for r in new_fit:
        for side in ('a','b'):
            if r['features']['panda_history_'+side]:continue
            team=r['team_'+side];key=inverse.get(team)
            occurrences=[h for h in data['history'] if h.get('source_kind')=='pandascore' and team in (h['team_a'],h['team_b'])]
            exact_ids=sorted({'pandascore:'+str(o['opponent']['id']) for p in raw.values() for o in p.get('opponents',[]) if o.get('opponent') and name_key(o['opponent']['name'])==name_key(r['team_'+side+'_name'])})
            reason=('no confirmed PandaScore ID mapping' if not key else 'no eligible completed/available earlier PandaScore match')
            missing.append(dict(map_id=r['id'],team=team,name=r['team_'+side+'_name'],start=r['start'],pandascore_id=key,
                                exact_name_source_ids=exact_ids,source_history_matches=len(occurrences),reason=reason))
    all_keys=list(old_fit[0]['features'])
    keep,drop=deduplicated_columns(new_fit,all_keys)
    old_keep,old_drop=deduplicated_columns(old_fit,all_keys)
    write('history_audit.json',dict(fit_rows=len(new_fit),cold_rows_before=cold(old_fit),cold_rows_after=cold(new_fit),
        missing_team_observations=len(missing),missing_reasons=dict(Counter(m['reason'] for m in missing)),missing=missing,
        exact_columns_before=len(old_keep),exact_columns_after=len(keep),duplicate_aliases_before=old_drop,duplicate_aliases_after=drop,
        repaired_teams={key:dict(**v,train_maps=sum(team in (r['team_a'],r['team_b']) for r in new_fit),
            train_maps_with_panda=sum(team in (r['team_a'],r['team_b']) and r['features']['panda_history_'+('a' if r['team_a']==team else 'b')]>0 for r in new_fit))
            for key,v in audit.items() for team in [v['canonical']]},
        events_filled={key:sum(r['features'].get(key) is not None for r in new_fit) for key in ('adr_diff','opening_diff','trade_diff')}))
    pd.DataFrame([{**{k:v for k,v in r.items() if k in ('id','series_id','team_a','team_b','team_a_name','team_b_name','start','map_name','team_a_win')},**r['features']} for r in new_fit]).to_csv(out/'train_audit_fixed.csv',index=False)
    write('development_dataset.json',rows)
    predictions=[];fold_info=[];domain=[]
    for i,fold in enumerate(walk_forward_splits(rows,boundaries)):
        tr,va=fold['train'],fold['validation'];y=np.array([r['team_a_win'] for r in va])
        assert not {r['series_id'] for r in tr}&{r['series_id'] for r in va}
        models={'Elo':CalibratedMapElo().fit(tr)}
        for name in ('A','B'):models[name]=SymmetricMapModel('catboost',name,deduplicate=True).fit(tr)
        scores={};dedup={}
        for name,model in models.items():
            p=model.predict(va);scores[name]=metric(y,p)
            predictions.extend(dict(fold=i+1,model=name,map_id=r['id'],series_id=r['series_id'],y=int(label),p=float(prob)) for r,label,prob in zip(va,y,p))
            joblib.dump(model,out/(f'fold_{i+1}_{name}.joblib'))
            restored=joblib.load(out/(f'fold_{i+1}_{name}.joblib'))
            assert np.array_equal(p,restored.predict(va))
            swapped=[{**r,'features':{k:-v if v is not None else None for k,v in r['features'].items()}} for r in va]
            swap_error=float(np.max(np.abs(p+model.predict(swapped)-1)))
            assert swap_error<1e-12
            domain.append(dict(fold=i+1,model=name,swap_error=swap_error,reload_equal=True))
            if name!='Elo':dedup[name]=dict(kept=model.input_columns,dropped=model.dropped_columns)
        fold_info.append(dict(fold=i+1,start=fold['start'],end=fold['end'],train_maps=len(tr),validation_maps=len(va),
            train_ids=[r['id'] for r in tr],validation_ids=[r['id'] for r in va],metrics=scores,elo_slope=models['Elo'].slope,
            deduplication=dedup,cold_train=cold(tr),cold_validation=cold(va)))
        print('Completed Elo/A/B window '+str(i+1)+' '+str({k:round(v['log_loss'],6) for k,v in scores.items()}),flush=True)
        write('progress.json',fold_info)
    pooled={}
    for name in ('Elo','A','B'):
        ps=[p for p in predictions if p['model']==name]
        pooled[name]=metric(np.array([p['y'] for p in ps]),np.array([p['p'] for p in ps]))
    after={str(p):sha_file(p) for p in protected if p.is_file()};assert before==after
    old_test={r['id'] for r in frozen if instant(r['start'])>=exclusion}
    assert not old_test & {p['map_id'] for p in predictions}
    write('domain_checks.json',dict(models=domain,old_test_excluded=True,original_artifacts_sqlite_ui_unchanged=True,hashes=after,
        source_same_series_excluded=True,explicit_model_feature_whitelist=True,train_only_dedup_calibration=True))
    report=dict(folds=fold_info,pooled=pooled,pooled_delta_catboost_minus_elo={k:pooled[k]['log_loss']-pooled['Elo']['log_loss'] for k in ('A','B')},
        mean_sd_log_loss={k:dict(mean=float(np.mean([f['metrics'][k]['log_loss'] for f in fold_info])),
             sd=float(np.std([f['metrics'][k]['log_loss'] for f in fold_info],ddof=1))) for k in pooled},
        fits=dict(catboost=8,elo=4,C=0,final_refits=0),publishable=False,test_evaluation_performed=False,
        limitation='Previously used development windows; retrospective identities, research availability. Future independent evaluation required.')
    write('report.json',report);write('validation_predictions.json',predictions)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',required=True)
    p.add_argument('--staging',default='reports/rlin_180/staging.sqlite')
    p.add_argument('--pandascore',default='data/cs2.db')
    p.add_argument('--processing',default='reports/rlin_180/processing_manifest.json')
    p.add_argument('--availability-mode',choices=sorted(SCHEMAS),default='strict')
    p.add_argument('--label-qc',choices=['full-event','map-result'],default='full-event')
    p.add_argument('--bundle',help='Reuse a frozen bundle for short experiments; no raw reread')
    p.add_argument('--walk-forward',action='store_true',help='Bounded 4-window validation, old test excluded')
    p.add_argument('--elo-audit',action='store_true',help='Confirmed history repair; fixed Elo/A/B on existing windows')
    # Importable module identity is necessary for joblib artifacts made by -m.
    from cs2_predictor.map_training import run as module_run,walk_forward_run,elo_audit_run
    args=p.parse_args()
    if args.elo_audit:
        r=elo_audit_run(args.output,args.bundle or 'reports/map_result_v1/unified/bundle.json',args.pandascore)
        print(json.dumps(dict(pooled=r['pooled'],delta=r['pooled_delta_catboost_minus_elo']),ensure_ascii=False))
    elif args.walk_forward:
        r=walk_forward_run(args.output,args.bundle or 'reports/map_result_v1/unified/bundle.json')
        print(json.dumps(dict(selected=r['selected'],summary=r['summary']),ensure_ascii=False))
    else:
        values=vars(args);values.pop('walk_forward');values.pop('elo_audit');r=module_run(**values)
        print(json.dumps({k:r[k] for k in ('counts','splits','informative_train_rows','classifier_training_performed')},ensure_ascii=False))

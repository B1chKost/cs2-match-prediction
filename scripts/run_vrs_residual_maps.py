"""Run one locked residual/map experiment; no production or journal mutations."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.experiment_stats import paired_block_intervals
from scripts.baseline_research_models import FitBudget
from scripts.confirmed_player_identity import confirmed_team_map
from scripts.map_native_models import swap_maps
from scripts.native_baseline_models import swap_rich
from scripts.run_baseline_research import ROOT, sha, scalar_metrics
from scripts.run_map_native_missing import read, write
from scripts.run_player_strength import source_context, coverage, MAPS
from scripts.vrs_strength_models import VrsScale, vrs_features
from scripts.vrs_residual_models import VrsResidual, monthly_priors, latent_map_probability, purge_map_strength_history, covered

STUDY=ROOT/'reports/vrs_residual_maps_20261117_v1'
CORRECTED=ROOT/'reports/player_vrs_corrected_20261117_v1/run'


def diagnostics(feature):
    return dict(best_of=feature.best_of,tier=feature.get('tier'),
        vrs_both=bool(np.isfinite(feature.vrs_points_a) and np.isfinite(feature.vrs_points_b)),**coverage(feature))


def fit_once(path,budget,key,fit,resume):
    path=Path(path);claimed=(budget.root/(key+'.json')).exists()
    if path.exists():
        if not resume or not claimed:raise RuntimeError('Saved model without an authorized claimed resume')
        return joblib.load(path)
    if claimed:raise RuntimeError('Fit already claimed without a saved artifact; repeat forbidden')
    budget.claim(key);model=fit();joblib.dump(model,path)
    return model


def restore_priors(data,output,audit):
    stored=pd.read_csv(output/'training_with_past_priors.csv',float_precision='round_trip').set_index('id')
    assert set(stored.index)==set(data.id) and stored.index.is_unique
    selected=stored.loc[data.id]
    for info in audit:
        at=pd.Timestamp(info['cutoff'])
        assert at==pd.Timestamp(info['month']+'-01T00:00:00Z')-pd.Timedelta(microseconds=1)
        train=data[pd.to_datetime(data.end,utc=True,format='ISO8601')<at]
        assert train.id.astype(int).tolist()==info['train_ids']
        target=data[data.id.isin(info['validation_ids'])]
        scale=VrsScale();scale.theta_=info['theta']
        np.testing.assert_array_equal(scale.predict(target,np.full(len(target),.5)),stored.loc[target.id].prior_p.to_numpy())
        assert stored.loc[target.id].prior_as_of.eq(info['cutoff']).all()
    priors=selected[['prior_p','prior_as_of','prior_label_end_max']].copy();priors.index=data.index
    return priors


def run(output,resume=False):
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):raise ValueError('Use isolated reports')
    if not resume:output.mkdir(parents=True,exist_ok=False)
    elif not output.is_dir():raise ValueError('Missing research checkpoint')
    protocol=read(STUDY/'protocol.json')
    assert protocol['fit_budget']['research_total_max']==16
    if resume:assert read(output/'protocol.json')==protocol
    else:write(output/'protocol.json',protocol)
    protected=read(ROOT/'reports/model_market_transfer_20261117_v1/protected_before.json')
    assert all(sha(path)==value for path,value in protected.items())
    if resume:assert read(output/'protected_before.json')==protected
    else:write(output/'protected_before.json',protected)
    inputs=[STUDY/'protocol.json',CORRECTED/'dataset.csv',CORRECTED/'market_features.csv',CORRECTED/'predictions.csv',
        ROOT/'reports/market_gap_diagnosis_20261117_v1/components.csv',MAPS/'dataset.json',MAPS/'domain_checks.json',MAPS/'predictions.csv',
        ROOT/'reports/map_native_missing_20261117_v1/bridge_verified/predictions.csv',
        ROOT/'reports/player_strength_20261117_v1/run/vrs_snapshots.json',
        ROOT/'reports/history_elo_v1/run/mapping_evidence.json',ROOT/'reports/map_result_v1/unified/bundle.json',
        *[CORRECTED/f'fold{fold}_vrs_scale.joblib' for fold in range(1,5)],
        *[MAPS/f'fold{fold}_context_source_adr.joblib' for fold in range(4)]]
    hashes={str(path):sha(path) for path in inputs}
    if resume:assert read(output/'input_hashes.json')==hashes
    else:write(output/'input_hashes.json',hashes)
    code=[*sorted((ROOT/'scripts').glob('*.py')),*sorted((ROOT/'cs2_predictor').glob('*.py'))]
    current={str(path):sha(path) for path in code}
    if resume:
        original=read(output/'code_hashes.json')
        changed=[path for path,value in original.items() if current.get(path)!=value]
        assert changed==[str(Path(__file__).resolve())] and set(current)==set(original)
        state=[*sorted((output/'fit_ledger').glob('*.json')),*sorted(output.glob('*.joblib')),
            output/'monthly_prior_audit.json',output/'training_with_past_priors.csv',output/'series_predictions.csv']
        write(output/'resume_audit.json',dict(reason='Fix missing optional market tier diagnostic; resume saved weights without refitting. Model features, loss and parameters unchanged.',
            at=pd.Timestamp.now(tz='UTC').isoformat(),changed_code=changed,original_code=original[changed[0]],corrected_code=current[changed[0]],
            checkpoint_hashes={str(path):sha(path) for path in state}))
    else:write(output/'code_hashes.json',current)
    write(output/'effective_code_hashes.json',current)
    data=pd.read_csv(CORRECTED/'dataset.csv',float_precision='round_trip')
    previous=pd.read_csv(CORRECTED/'predictions.csv',float_precision='round_trip')
    folds=previous[(previous.cohort=='full')&(previous.model=='vrs_scale_half_old')].copy()
    cutoff=max(pd.Timestamp(joblib.load(CORRECTED/f'fold{fold}_vrs_scale.joblib').cutoff_) for fold in folds.fold.unique())
    data=data[pd.to_datetime(data.end,utc=True,format='ISO8601')<cutoff].copy()
    budget=FitBudget(output/'fit_ledger',16)
    if resume:
        audit=read(output/'monthly_prior_audit.json');priors=restore_priors(data,output,audit)
    else:
        priors,audit=monthly_priors(data,claim=budget.claim)
        write(output/'monthly_prior_audit.json',audit)
    assert sum(a['fitted'] for a in audit)<=8
    data=pd.concat([data,priors],axis=1)
    if not resume:data.to_csv(output/'training_with_past_priors.csv',index=False,float_format='%.17g')
    full=pd.read_csv(CORRECTED/'dataset.csv',float_precision='round_trip')
    market=pd.read_csv(ROOT/'reports/market_gap_diagnosis_20261117_v1/components.csv',float_precision='round_trip')
    mdata=pd.read_csv(CORRECTED/'market_features.csv',float_precision='round_trip')
    rows=[];checks=[]
    for fold,g in folds.groupby('fold',sort=True):
        scale=joblib.load(CORRECTED/f'fold{fold}_vrs_scale.joblib');at=pd.Timestamp(scale.cutoff_)
        train=data[pd.to_datetime(data.end,utc=True,format='ISO8601')<at]
        val=full.set_index('id',drop=False).loc[g.id.astype(int)]
        assert not set(train.id)&set(val.id)
        assert (pd.to_datetime(val.start,utc=True,format='ISO8601')>=at).all()
        path=output/f'fold{fold}_vrs_residual.joblib'
        model=fit_once(path,budget,f'series_{fold}_residual',lambda:VrsResidual().fit(train,at),resume)
        assert model.cutoff_==at.isoformat() and model.training_ids_==train.loc[covered(train),'id'].astype(int).tolist()
        prior=scale.predict(val,g.p_old.to_numpy())
        raw=model.predict(val,prior,g.p_old.to_numpy())
        np.testing.assert_allclose(raw+model.predict(swap_rich(val),1-prior,1-g.p_old.to_numpy()),1,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(raw,joblib.load(path).predict(val,prior,g.p_old.to_numpy()))
        positions=np.flatnonzero(market.model_fold.to_numpy()==fold)
        mg=market.iloc[positions];mf=mdata.iloc[positions]
        mprior=scale.predict(mf,mg.p_model.to_numpy());mraw=model.predict(mf,mprior,mg.p_model.to_numpy())
        for name,p,mp in [('residual',raw,mraw),('residual_half_old',(raw+g.p_old.to_numpy())/2,(mraw+mg.p_model.to_numpy())/2)]:
            for i,r in enumerate(g.to_dict('records')):
                feature=val.iloc[i]
                rows.append(dict(unit='series',cohort='full',fold=int(fold),model=name,id=int(r['id']),start=r['start'],
                    y=int(r['y']),p=float(p[i]),p_old=float(r['p_old']),p_control=float(r['p']),p_vrs=float(prior[i]),
                    **diagnostics(feature)))
            for i,r in enumerate(mg.to_dict('records')):
                feature=mf.iloc[i]
                rows.append(dict(unit='series',cohort='market',fold=int(fold),model=name,id=int(r['local_id']),start=r['asof'],match_start=r['start'],
                    y=int(r['y']),p=float(mp[i]),p_old=float(r['p_model']),p_control=float((mprior[i]+r['p_model'])/2),p_vrs=float(mprior[i]),p_market=float(r['p_market']),
                    **diagnostics(feature)))
        checks.append(dict(unit='series',fold=int(fold),cutoff=at.isoformat(),train_ids=model.training_ids_,validation_ids=val.id.astype(int).tolist(),
            swap=True,reload_exact=True,prior_provenance='monthly_prior_audit.json',covered_train_rows=model.fit_rows_))
        pd.DataFrame(rows).to_csv(output/'series_predictions.csv',index=False,float_format='%.17g')
        print('Residual series fold',fold,'done; covered train',model.fit_rows_,flush=True)

    # Map target identities are already canonical; new series identity repair is evidence-only.
    _,_,sources,parents=source_context()
    bundle=read(ROOT/'reports/map_result_v1/unified/bundle.json')
    canonical=confirmed_team_map(bundle['teams'],read(ROOT/'reports/history_elo_v1/run/mapping_evidence.json'))
    keys={r['id']:r['source_key'] for r in read(ROOT/'reports/dual_study_20261117_v1/frozen/inputs.json')['teams']}
    def identity(team):
        source=keys.get(int(team),'pandascore:'+str(-int(team)))
        return canonical.get(source,source)
    full=full.assign(ca=full.team_a.map(identity),cb=full.team_b.map(identity),
        parent=full.id.map(lambda key:parents.get(sources[int(key)],sources[int(key)])))
    map_data={r['id']:r for r in read(MAPS/'dataset.json')}
    snapshots=read(ROOT/'reports/player_strength_20261117_v1/run/vrs_snapshots.json')
    latent=pd.read_csv(ROOT/'reports/map_native_missing_20261117_v1/bridge_verified/predictions.csv',float_precision='round_trip')
    latent=latent[latent.model=='latent_map_prior'].set_index('map_id')
    oldmaps=pd.read_csv(MAPS/'predictions.csv',float_precision='round_trip')
    oldmaps=oldmaps[oldmaps.model=='context_source_adr/half_latent'].set_index('map_id')
    map_rows=[]
    for info in read(MAPS/'domain_checks.json'):
        if info['model']!='context_source_adr':continue
        fold=int(info['fold']);targets=[map_data[key] for key in info['validation_ids']]
        at=pd.Timestamp(info['cutoff'])
        assert all(pd.Timestamp(r['start'])>=at for r in targets)
        train,removed=purge_map_strength_history(full,targets,at)
        path=output/f'map_fold{fold}_vrs_scale.joblib'
        scale=fit_once(path,budget,f'map_{fold}_vrs_scalar',lambda:VrsScale().fit(train,at),resume)
        assert scale.cutoff_==at.isoformat()
        features=pd.DataFrame([vrs_features(target,snapshots,historical=True) for target in targets])
        features['best_of']=1
        oldprior=latent.loc[info['validation_ids']].p.to_numpy()
        prior=latent_map_probability(features,scale.theta_,oldprior)
        np.testing.assert_allclose(prior+latent_map_probability(swap_rich(features),scale.theta_,1-oldprior),1,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(prior,latent_map_probability(features,joblib.load(path).theta_,oldprior))
        cb=joblib.load(MAPS/f'fold{fold}_context_source_adr.joblib');raw=cb.predict(targets)
        np.testing.assert_allclose(raw+cb.predict(swap_maps(targets)),1,atol=1e-12,rtol=0)
        old=(raw+oldprior)/2
        np.testing.assert_allclose(old,oldmaps.loc[info['validation_ids']].p.to_numpy(),atol=1e-15,rtol=0)
        y=np.array([r['team_a_win'] for r in targets])
        np.testing.assert_array_equal(y,latent.loc[info['validation_ids']].y.to_numpy())
        for name,probs in [('vrs_latent',prior),('half_vrs_half_map_cb',(raw+prior)/2)]:
            for i,r in enumerate(targets):
                map_rows.append(dict(unit='map',cohort='full',fold=fold,model=name,id=r['id'],series_id=r['series_id'],start=r['start'],
                    y=int(y[i]),p=float(probs[i]),p_old=float(old[i]),p_control=float(old[i]),
                    vrs_both=bool(np.isfinite(features.iloc[i].vrs_points_a) and np.isfinite(features.iloc[i].vrs_points_b)),map_name=r['map_name']))
        checks.append(dict(unit='map',fold=fold,cutoff=at.isoformat(),train_ids=train.id.astype(int).tolist(),validation_ids=info['validation_ids'],
            excluded_parent_or_near_pair_ids=removed,theta=scale.theta_,covered_train_rows=scale.train_rows_,swap=True,reload_exact=True,old_forecast_exact=True))
        pd.DataFrame(map_rows).to_csv(output/'map_predictions.csv',index=False,float_format='%.17g')
        print('VRS map fold',fold,'done; covered train',scale.train_rows_,'purged',len(removed),flush=True)
    frame=pd.DataFrame(rows+map_rows);metrics=[];intervals={}
    for (unit,cohort,name),g in frame.groupby(['unit','cohort','model']):
        assert len(g)==(498 if unit=='map' else 466 if cohort=='full' else 52)
        parts=[('pooled',g),*list(g.groupby('fold')),('vrs_both',g[g.vrs_both]),('vrs_missing',g[~g.vrs_both])]
        if unit=='series':parts.extend(('focus:'+key,h) for key,h in g.groupby('focus_slice'))
        for label,part in parts:
            if not len(part):continue
            for variant,column in [(name,'p'),('old','p_old'),('frozen_control','p_control')]:
                metrics.append(dict(unit=unit,cohort=cohort,model=variant,comparison=name,slice=str(label),**scalar_metrics(part.y,part[column])))
            if cohort=='market':metrics.append(dict(unit=unit,cohort=cohort,model='market',comparison=name,slice=str(label),**scalar_metrics(part.y,part.p_market)))
        key=unit+'/'+cohort+'/'+name
        blocks=g.match_start.str[:10] if cohort=='market' else g.start.str[:10]
        intervals[key]=paired_block_intervals(g.y,g.p,g.p_control,blocks,repeats=2000,seed=42)
        if unit=='map':intervals[key+'/series']=paired_block_intervals(g.y,g.p,g.p_control,g.series_id,repeats=2000,seed=42)
        if cohort=='market':intervals[key+'/market']=paired_block_intervals(g.y,g.p,g.p_market,blocks,repeats=2000,seed=42)
    pd.DataFrame(metrics).to_csv(output/'metrics.csv',index=False)
    write(output/'paired_intervals.json',intervals);write(output/'domain_checks.json',checks)
    count=len(list((output/'fit_ledger').glob('*.json')));assert count<=16
    assert all(sha(path)==value for path,value in protected.items())
    assert all(sha(path)==value for path,value in read(output/'input_hashes.json').items())
    assert all(sha(path)==value for path,value in read(output/'effective_code_hashes.json').items())
    write(output/'completion.json',dict(research_fits=count,monthly_scalar_fits=sum(a['fitted'] for a in audit),catboost_fits=4,map_scalar_fits=4,
        production_unchanged=True,live_candidate_unchanged=True,publishable=False,independent_evaluation=False,historical_availability_verified=False))
    print(pd.DataFrame(metrics).query("slice=='pooled'").to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    run(args.output,args.resume)

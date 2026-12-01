"""Confirmed-identity correction: fixed recipes, new data/artifacts only."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.maps import instant
from cs2_predictor.experiment_stats import paired_block_intervals
from scripts.confirmed_player_identity import confirmed_team_map
from scripts.player_strength_models import PlayerCatBoost
from scripts.vrs_strength_models import VrsCatBoost,VrsScale,vrs_features
from scripts.native_baseline_models import swap_rich
from scripts.run_player_strength import source_context,coverage,target_from_row,STUDY,BASE,SERIES
from scripts.run_baseline_research import ROOT,sha,scalar_metrics
from scripts.run_map_native_missing import read,write

OUT=ROOT/'reports/player_vrs_corrected_20261117_v1'


def run(output):
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):raise ValueError('Use isolated reports')
    output.mkdir(parents=True,exist_ok=False)
    write(output/'protocol.json',read(OUT/'protocol.json'))
    protected=read(ROOT/'reports/model_market_transfer_20261117_v1/protected_before.json')
    assert all(sha(p)==h for p,h in protected.items());write(output/'protected_before.json',protected)
    inputs=[ROOT/'reports/history_elo_v1/run/mapping_evidence.json',ROOT/'reports/map_result_v1/unified/bundle.json',STUDY/'run/dataset.csv',
            STUDY/'run/market_features.csv',STUDY/'run/predictions.csv',STUDY/'run/vrs_snapshots.json',STUDY/'player_observations.json',OUT/'protocol.json']
    write(output/'input_hashes.json',{str(p):sha(p) for p in inputs})
    write(output/'code_hashes.json',{str(p):sha(p) for p in [Path(__file__),ROOT/'scripts/confirmed_player_identity.py',ROOT/'scripts/player_strength_models.py',ROOT/'scripts/player_strength_data.py',ROOT/'scripts/vrs_strength_models.py',ROOT/'scripts/run_player_strength.py']})
    history,old_identity,sources,parents=source_context()
    audit=read(inputs[0]);canonical=confirmed_team_map(read(inputs[1])['teams'],audit)
    keys={r['id']:r['source_key'] for r in read(ROOT/'reports/dual_study_20261117_v1/frozen/inputs.json')['teams']}
    def identity(team):
        key=keys.get(int(team),'pandascore:'+str(-int(team)))
        return canonical.get(key,key)
    write(output/'identity_evidence.json',audit)
    assert history.observations==read(STUDY/'player_observations.json')
    assert history.snapshots==read(STUDY/'run/vrs_snapshots.json')
    write(output/'map_input_check.json',dict(observations_exact=True,snapshots_exact=True,map_target_ids_already_hltv=True,
        map_dataset_sha256=sha(STUDY/'run/map_dataset.json'),map_refits=0,reason='Correction changes only PandaScore-to-HLTV target identity; map inputs/feature function unchanged'))
    def enrich(frame,starts=None):
        values=[]
        for i,r in enumerate(frame.to_dict('records')):
            target=target_from_row(r,identity,sources,parents,starts.get(r['id']) if starts else None)
            values.append({**history.features(target),**vrs_features(target,history.snapshots,historical=True),
                **{'focus_'+k:v for k,v in history.focus(target).items()}})
            if (i+1)%1500==0:print('Corrected features',i+1,flush=True)
        extra=pd.DataFrame(values);original=frame.drop(columns=[c for c in extra if c in frame]).reset_index(drop=True)
        return pd.concat([original,extra],axis=1)
    original=pd.read_csv(STUDY/'run/dataset.csv',float_precision='round_trip')
    data=enrich(original);data.to_csv(output/'dataset.csv',index=False,float_format='%.17g')
    market=pd.read_csv(ROOT/'reports/market_gap_diagnosis_20261117_v1/components.csv',float_precision='round_trip')
    mdata=pd.read_csv(STUDY/'run/market_features.csv',float_precision='round_trip');starts={}
    for i,r in enumerate(market.to_dict('records')):
        key=int(mdata.iloc[i].id);sources[key]=sources[int(r['local_id'])];starts[key]=r['start']
    mdata=enrich(mdata,starts);mdata.to_csv(output/'market_features.csv',index=False,float_format='%.17g')
    for c in original:
        if not c.startswith(('player_','focus_')):np.testing.assert_equal(original[c].to_numpy(),data[c].to_numpy())
    previous=pd.read_csv(STUDY/'run/predictions.csv',float_precision='round_trip')
    previous=previous[(previous.unit=='series')&(previous.cohort=='full')&(previous.model=='swing')].copy();previous['id']=previous.id.astype(int)
    budget=FitBudget(output/'fit_ledger',16);rows=[];checks=[]
    for fold,g in previous.groupby('fold',sort=True):
        at=pd.Timestamp(joblib.load(SERIES/f'fold{fold}_BT_majority_link.joblib').cutoff_)
        train=data[pd.to_datetime(data.end,utc=True,format='ISO8601')<at];val=data.set_index('id').loc[g.id]
        assert not set(train.id)&set(g.id)
        positions=np.flatnonzero(market.model_fold.to_numpy()==fold)
        models={'player_swing':PlayerCatBoost('swing'),'vrs_cb':VrsCatBoost(False),'vrs_player_cb':VrsCatBoost(True),'vrs_scale':VrsScale()}
        for name,model in models.items():
            budget.claim(f'{fold}_{name}');model.fit(train,at)
            path=output/f'fold{fold}_{name}.joblib';joblib.dump(model,path)
            if name=='vrs_scale':
                raw=model.predict(val,g.p_old.to_numpy());p=raw
                mp=model.predict(mdata.iloc[positions],market.iloc[positions].p_model.to_numpy())
                rev=model.predict(swap_rich(val),1-g.p_old.to_numpy());reload=joblib.load(path).predict(val,g.p_old.to_numpy())
            else:
                raw=model.predict(val);p=(raw+g.p_prior.to_numpy())/2
                mp=(model.predict(mdata.iloc[positions])+market.iloc[positions].p_bt_smooth.to_numpy())/2
                rev=model.predict(swap_rich(val));reload=joblib.load(path).predict(val)
            np.testing.assert_allclose(raw+rev,1,atol=1e-12,rtol=0);np.testing.assert_array_equal(raw,reload)
            forecasts=[(name,p,mp)]
            if name=='vrs_scale':forecasts.append(('vrs_scale_half_old',(p+g.p_old.to_numpy())/2,(mp+market.iloc[positions].p_model.to_numpy())/2))
            for label,probs,mprobs in forecasts:
                for i,r in enumerate(g.to_dict('records')):
                    f=val.iloc[i]
                    rows.append(dict(unit='series',cohort='full',fold=int(fold),model=label,id=int(r['id']),start=r['start'],y=int(r['y']),p=float(probs[i]),p_prior=float(r['p_prior']),p_old=float(r['p_old']),
                        vrs_both=bool(np.isfinite(f.vrs_points_a) and np.isfinite(f.vrs_points_b)),**coverage(f)))
                for i,prob in zip(positions,mprobs):
                    r=market.iloc[i];f=mdata.iloc[i]
                    rows.append(dict(unit='series',cohort='market',fold=int(fold),model=label,id=int(r.local_id),start=r['asof'],match_start=r['start'],y=int(r.y),p=float(prob),p_old=float(r.p_model),p_market=float(r.p_market),
                        vrs_both=bool(np.isfinite(f.vrs_points_a) and np.isfinite(f.vrs_points_b)),**coverage(f)))
            checks.append(dict(fold=int(fold),model=name,cutoff=at.isoformat(),train_ids=train.id.tolist(),validation_ids=g.id.tolist(),swap=True,reload_exact=True,
                theta=getattr(model,'theta_',None),vrs_train_rows=getattr(model,'train_rows_',None)))
        print('Corrected identity fold',fold,'complete',flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(output/'predictions.csv',index=False,float_format='%.17g')
    metrics=[];intervals={}
    for (cohort,name),g in frame.groupby(['cohort','model']):
        assert len(g)==(466 if cohort=='full' else 52)
        parts=[('pooled',g),*list(g.groupby('fold')),*[('focus:'+k,h) for k,h in g.groupby('focus_slice')],
            ('any_top60',g[(g.focus_rank_a<=60)|(g.focus_rank_b<=60)])]
        for label,part in parts:
            if not len(part):continue
            for variant,col in [(name,'p'),('old','p_old')]:metrics.append(dict(cohort=cohort,model=variant,comparison=name,slice=str(label),**scalar_metrics(part.y,part[col])))
        blocks=g.match_start.str[:10] if cohort=='market' else g.start.str[:10]
        intervals[cohort+'/'+name]=paired_block_intervals(g.y,g.p,g.p_old,blocks,repeats=2000,seed=42)
        if cohort=='market':intervals[cohort+'/'+name+'/market']=paired_block_intervals(g.y,g.p,g.p_market,blocks,repeats=2000,seed=42)
    pd.DataFrame(metrics).to_csv(output/'metrics.csv',index=False)
    write(output/'paired_intervals.json',intervals);write(output/'domain_checks.json',checks)
    assert len(list((output/'fit_ledger').glob('*.json')))==16
    assert all(sha(p)==h for p,h in protected.items())
    assert all(sha(p)==h for p,h in read(output/'input_hashes.json').items())
    write(output/'completion.json',dict(research_fits=16,catboost_fits=12,scalar_fits=4,production_unchanged=True,publishable=False,historical_availability_verified=False,independent_evaluation=False))
    print(pd.DataFrame(metrics).query("slice=='pooled'").to_string(index=False),flush=True)


from scripts.baseline_research_models import FitBudget

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)

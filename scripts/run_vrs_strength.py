"""One bounded dated-strength contrast, preserving earlier models and cohorts."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.experiment_stats import paired_block_intervals
from scripts.baseline_research_models import FitBudget
from scripts.native_baseline_models import swap_rich
from scripts.player_strength_models import PlayerCatBoost
from scripts.vrs_strength_models import vrs_features, VrsCatBoost, VrsScale
from scripts.run_player_strength import source_context, target_from_row, coverage, STUDY, BASE, SERIES
from scripts.run_baseline_research import ROOT, sha, scalar_metrics
from scripts.run_map_native_missing import read, write

OUT=ROOT/'reports/vrs_strength_20261117_v1'


def run(output):
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):
        raise ValueError('Use reports isolation')
    output.mkdir(parents=True,exist_ok=False)
    protocol=read(OUT/'protocol.json');write(output/'protocol.json',protocol)
    protected=read(ROOT/'reports/model_market_transfer_20261117_v1/protected_before.json')
    assert all(sha(p)==h for p,h in protected.items())
    write(output/'protected_before.json',protected)
    inputs=[OUT/'protocol.json',STUDY/'run/dataset.csv',STUDY/'run/market_features.csv',STUDY/'run/predictions.csv',STUDY/'run/vrs_snapshots.json']
    write(output/'input_hashes.json',{str(p):sha(p) for p in inputs})
    write(output/'code_hashes.json',{str(p):sha(p) for p in [Path(__file__),ROOT/'scripts/vrs_strength_models.py',ROOT/'scripts/player_strength_models.py',ROOT/'scripts/run_player_strength.py',ROOT/'scripts/player_strength_data.py']})
    _,identity,sources,parents=source_context()
    snapshots=read(STUDY/'run/vrs_snapshots.json')
    def enrich(frame,starts=None):
        values=[vrs_features(target_from_row(r,identity,sources,parents,starts.get(r['id']) if starts else None),snapshots,historical=True) for r in frame.to_dict('records')]
        return pd.concat([frame.reset_index(drop=True),pd.DataFrame(values)],axis=1)
    data=enrich(pd.read_csv(STUDY/'run/dataset.csv',float_precision='round_trip'))
    data.to_csv(output/'dataset.csv',index=False,float_format='%.17g')
    market=pd.read_csv(ROOT/'reports/market_gap_diagnosis_20261117_v1/components.csv',float_precision='round_trip')
    mdata=pd.read_csv(STUDY/'run/market_features.csv',float_precision='round_trip')
    starts={}
    for i,r in enumerate(market.to_dict('records')):
        key=int(mdata.iloc[i].id);sources[key]=sources[int(r['local_id'])];starts[key]=r['start']
    mdata=enrich(mdata,starts);mdata.to_csv(output/'market_features.csv',index=False,float_format='%.17g')
    previous=pd.read_csv(STUDY/'run/predictions.csv',float_precision='round_trip')
    previous=previous[(previous.unit=='series')&(previous.cohort=='full')&(previous.model=='swing')].copy()
    previous['id']=previous.id.astype(int)
    budget=FitBudget(output/'fit_ledger',12);rows=[];checks=[]
    for fold,g in previous.groupby('fold',sort=True):
        bo=joblib.load(SERIES/f'fold{fold}_BT_majority_link.joblib');at=pd.Timestamp(bo.cutoff_)
        train=data[pd.to_datetime(data.end,utc=True,format='ISO8601')<at]
        val=data.set_index('id').loc[g.id]
        assert not set(train.id)&set(g.id)
        assert (pd.to_datetime(val.start,utc=True,format='ISO8601')>=at).all()
        np.testing.assert_allclose((joblib.load(STUDY/f'run/fold{fold}_series_swing.joblib').predict(val)+g.p_prior.to_numpy())/2,g.p,atol=1e-12,rtol=0)
        positions=np.flatnonzero(market.model_fold.to_numpy()==fold)
        models={}
        for name,players in [('vrs_cb',False),('vrs_player_cb',True)]:
            budget.claim(f'{fold}_{name}');models[name]=VrsCatBoost(players).fit(train,at)
        budget.claim(f'{fold}_vrs_scale');models['vrs_scale']=VrsScale().fit(train,at)
        for name,model in models.items():
            path=output/f'fold{fold}_{name}.joblib';joblib.dump(model,path)
            if name=='vrs_scale':
                p=model.predict(val,g.p_old.to_numpy())
                mp=model.predict(mdata.iloc[positions],market.iloc[positions].p_model.to_numpy())
                reverse=model.predict(swap_rich(val),1-g.p_old.to_numpy())
                reload=joblib.load(path).predict(val,g.p_old.to_numpy())
            else:
                p=(model.predict(val)+g.p_prior.to_numpy())/2
                mp=(model.predict(mdata.iloc[positions])+market.iloc[positions].p_bt_smooth.to_numpy())/2
                reverse=(model.predict(swap_rich(val))+1-g.p_prior.to_numpy())/2
                reload=(joblib.load(path).predict(val)+g.p_prior.to_numpy())/2
            np.testing.assert_allclose(p+reverse,1,atol=1e-12,rtol=0)
            np.testing.assert_array_equal(p,reload)
            predictions=[(name,p,mp)]
            if name=='vrs_scale':
                predictions.append(('vrs_scale_half_old',(p+g.p_old.to_numpy())/2,(mp+market.iloc[positions].p_model.to_numpy())/2))
            for label,probs,market_probs in predictions:
                for i,r in enumerate(g.to_dict('records')):
                    f=val.iloc[i]
                    rows.append(dict(cohort='full',fold=int(fold),model=label,id=int(r['id']),start=r['start'],y=int(r['y']),p=float(probs[i]),p_old=r['p_old'],p_player=r['p'],
                        vrs_both=bool(np.isfinite(f.vrs_points_a) and np.isfinite(f.vrs_points_b)),**coverage(f)))
                for i,prob in zip(positions,market_probs):
                    r=market.iloc[i];f=mdata.iloc[i]
                    rows.append(dict(cohort='market',fold=int(fold),model=label,id=int(r.local_id),start=r['asof'],match_start=r['start'],y=int(r.y),p=float(prob),p_old=float(r.p_model),p_market=float(r.p_market),
                        vrs_both=bool(np.isfinite(f.vrs_points_a) and np.isfinite(f.vrs_points_b)),**coverage(f)))
            checks.append(dict(fold=int(fold),model=name,train_ids=train.id.tolist(),validation_ids=g.id.tolist(),cutoff=at.isoformat(),swap=True,reload_exact=True,
                               theta=getattr(model,'theta_',None),vrs_train_rows=getattr(model,'train_rows_',None)))
        print('VRS strength fold',fold,'complete',flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(output/'predictions.csv',index=False,float_format='%.17g')
    metrics=[];intervals={}
    for (cohort,model),g in frame.groupby(['cohort','model']):
        assert len(g)==(466 if cohort=='full' else 52)
        parts=[('pooled',g),*list(g.groupby('fold')),*[('focus:'+s,part) for s,part in g.groupby('focus_slice')]]
        for label,part in parts:
            for variant,col in [(model,'p'),('old','p_old')]:
                metrics.append(dict(cohort=cohort,model=variant,comparison=model,slice=str(label),**scalar_metrics(part.y,part[col])))
        blocks=g.match_start.str[:10] if cohort=='market' else g.start.str[:10]
        intervals[cohort+'/'+model]=paired_block_intervals(g.y,g.p,g.p_old,blocks,repeats=2000,seed=42)
    pd.DataFrame(metrics).to_csv(output/'metrics.csv',index=False)
    write(output/'domain_checks.json',checks);write(output/'paired_intervals.json',intervals)
    assert len(list((output/'fit_ledger').glob('*.json')))==12
    assert all(sha(p)==h for p,h in protected.items())
    assert all(sha(p)==h for p,h in read(output/'input_hashes.json').items())
    write(output/'completion.json',dict(catboost_fits=8,scalar_fits=4,production_unchanged=True,cohorts_exposed=True,publishable=False,independent_evaluation=False))
    print(pd.DataFrame(metrics).query("slice=='pooled'").to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)

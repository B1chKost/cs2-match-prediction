"""One bounded four-fit joint VRS study on exposed data; no publication or refit."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.experiment_stats import paired_block_intervals
from scripts.baseline_research_models import FitBudget
from scripts.native_baseline_models import swap_rich
from scripts.run_baseline_research import ROOT,sha,scalar_metrics
from scripts.run_map_native_missing import read,write
from scripts.run_player_strength import coverage
from scripts.vrs_joint_performance import JointPerformance,PERFORMANCE

STUDY=ROOT/'reports/vrs_joint_performance_20261118_v1'
SOURCE=ROOT/'reports/player_vrs_corrected_20261117_v1/run'


def run(output):
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):raise ValueError('Use isolated reports')
    output.mkdir(parents=True,exist_ok=False)
    protocol=read(STUDY/'protocol.json');assert protocol['budget']['vector_fits_max']==4
    write(output/'protocol.json',protocol)
    protected=read(ROOT/'reports/model_market_transfer_20261117_v1/protected_before.json')
    assert all(sha(path)==value for path,value in protected.items());write(output/'protected_before.json',protected)
    inputs=[SOURCE/'dataset.csv',SOURCE/'market_features.csv',SOURCE/'predictions.csv',STUDY/'protocol.json',
        ROOT/'reports/market_gap_diagnosis_20261117_v1/components.csv',
        *[SOURCE/f'fold{fold}_vrs_scale.joblib' for fold in range(1,5)]]
    write(output/'input_hashes.json',{str(path):sha(path) for path in inputs})
    code=[Path(__file__),ROOT/'scripts/vrs_joint_performance.py',ROOT/'scripts/series_bo_models.py',
        ROOT/'scripts/vrs_strength_models.py',ROOT/'scripts/native_baseline_models.py',ROOT/'scripts/run_baseline_research.py']
    write(output/'code_hashes.json',{str(path):sha(path) for path in code})
    data=pd.read_csv(SOURCE/'dataset.csv',float_precision='round_trip')
    previous=pd.read_csv(SOURCE/'predictions.csv',float_precision='round_trip')
    reference=previous[(previous.cohort=='full')&(previous.model=='vrs_scale_half_old')]
    market=pd.read_csv(ROOT/'reports/market_gap_diagnosis_20261117_v1/components.csv',float_precision='round_trip')
    mdata=pd.read_csv(SOURCE/'market_features.csv',float_precision='round_trip')
    assert len(reference)==466 and len(market)==len(mdata)==52
    budget=FitBudget(output/'fit_ledger',4);rows=[];checks=[];parameters=[]
    for fold,g in reference.groupby('fold',sort=True):
        scale=joblib.load(SOURCE/f'fold{fold}_vrs_scale.joblib');at=pd.Timestamp(scale.cutoff_)
        train=data[pd.to_datetime(data.end,utc=True,format='ISO8601')<at]
        val=data.set_index('id',drop=False).loc[g.id.astype(int)]
        assert not set(train.id)&set(val.id) and (pd.to_datetime(val.start,utc=True,format='ISO8601')>=at).all()
        budget.claim(f'fold{fold}_joint');model=JointPerformance().fit(train,at)
        path=output/f'fold{fold}_joint.joblib';joblib.dump(model,path)
        old=g.p_old.to_numpy();raw=model.predict(val,old);vrs=scale.predict(val,old)
        np.testing.assert_allclose((vrs+old)/2,g.p.to_numpy(),atol=1e-15,rtol=0)
        np.testing.assert_allclose(raw+model.predict(swap_rich(val),1-old),1,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(raw,joblib.load(path).predict(val,old))
        np.testing.assert_array_equal(raw,model.predict(val[val.columns[::-1]],old))
        for bo in (1,3,5):
            probe=val.iloc[:10].assign(best_of=bo);fallback=old[:len(probe)]
            np.testing.assert_allclose(model.predict(probe,fallback)+model.predict(swap_rich(probe),1-fallback),1,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(model.predict(val.assign(vrs_points_a=np.nan),old),old)
        np.testing.assert_array_equal(model.predict(val.assign(best_of=np.nan),old),old)
        assert np.isfinite(raw).all() and ((raw>=0)&(raw<=1)).all()
        pos=np.flatnonzero(market.model_fold.to_numpy()==fold);mg=market.iloc[pos];mf=mdata.iloc[pos]
        mold=mg.p_model.to_numpy();mraw=model.predict(mf,mold);mvrs=scale.predict(mf,mold)
        for name,p,mp in [('joint_raw',raw,mraw),('joint_half_old',(raw+old)/2,(mraw+mold)/2)]:
            for i,r in enumerate(g.to_dict('records')):
                f=val.iloc[i]
                rows.append(dict(unit='series',cohort='full',fold=int(fold),model=name,id=int(r['id']),start=r['start'],
                    y=int(r['y']),p=float(p[i]),p_old=float(old[i]),p_vrs=float(vrs[i]),p_control=float(r['p']),
                    p_reference=float(vrs[i] if name=='joint_raw' else r['p']),best_of=f.best_of,tier=f.tier,
                    vrs_both=bool(np.isfinite(f.vrs_points_a) and np.isfinite(f.vrs_points_b)),**coverage(f)))
            for i,r in enumerate(mg.to_dict('records')):
                f=mf.iloc[i]
                rows.append(dict(unit='series',cohort='market',fold=int(fold),model=name,id=int(r['local_id']),start=r['asof'],match_start=r['start'],
                    y=int(r['y']),p=float(mp[i]),p_old=float(mold[i]),p_vrs=float(mvrs[i]),p_control=float((mvrs[i]+mold[i])/2),p_market=float(r['p_market']),
                    p_reference=float(mvrs[i] if name=='joint_raw' else (mvrs[i]+mold[i])/2),best_of=f.best_of,tier=f.get('tier'),
                    vrs_both=bool(np.isfinite(f.vrs_points_a) and np.isfinite(f.vrs_points_b)),**coverage(f)))
        checks.append(dict(fold=int(fold),cutoff=at.isoformat(),train_ids=model.training_ids_,validation_ids=val.id.astype(int).tolist(),
            covered_train_rows=model.fit_rows_,swap=True,reload_exact=True,schema_order=True,cold_exact_old=True,BO1_3_5=True,finite=True,
            shared_reference_level3='reports/vrs_residual_maps_20261117_v1/level3/report.md',publication=False))
        parameters.append(dict(fold=int(fold),theta=float(model.coefficients_[0]),vrs_reference_theta=scale.theta_,
            beta={key:float(value) for key,value in zip(PERFORMANCE,model.coefficients_[1:])},
            scales={key:float(value) for key,value in zip(PERFORMANCE,model.scales_)},iterations=model.iterations_,objective=model.objective_))
        pd.DataFrame(rows).to_csv(output/'predictions.csv',index=False,float_format='%.17g')
        print('Joint fold',fold,'done; eligibletrain',model.fit_rows_,'iterations',model.iterations_,flush=True)
    frame=pd.DataFrame(rows);metrics=[];intervals={}
    for (cohort,name),g in frame.groupby(['cohort','model']):
        assert len(g)==(466 if cohort=='full' else 52)
        parts=[('pooled',g),*list(g.groupby('fold')),('vrs_both',g[g.vrs_both]),('vrs_missing',g[~g.vrs_both]),
            ('any_top60',g[(g.focus_rank_a<=60)|(g.focus_rank_b<=60)]),
            ('both_players5',g[(g.player_covered_a==5)&(g.player_covered_b==5)])]
        parts.extend(('focus:'+str(key),part) for key,part in g.groupby('focus_slice'))
        parts.extend(('BO:'+str(key),part) for key,part in g.groupby('best_of'))
        for label,part in parts:
            if not len(part):continue
            for variant,column in [(name,'p'),('old','p_old'),('raw_vrs','p_vrs'),('frozen_mix','p_control')]:
                metrics.append(dict(cohort=cohort,model=variant,comparison=name,slice=str(label),**scalar_metrics(part.y,part[column])))
            if cohort=='market':metrics.append(dict(cohort=cohort,model='market',comparison=name,slice=str(label),**scalar_metrics(part.y,part.p_market)))
        blocks=g.match_start.str[:10] if cohort=='market' else g.start.str[:10]
        intervals[cohort+'/'+name]=paired_block_intervals(g.y,g.p,g.p_reference,blocks,repeats=2000,seed=42)
        if cohort=='market':intervals[cohort+'/'+name+'/market']=paired_block_intervals(g.y,g.p,g.p_market,blocks,repeats=2000,seed=42)
    pd.DataFrame(metrics).to_csv(output/'metrics.csv',index=False)
    write(output/'domain_checks.json',checks);write(output/'parameters.json',parameters);write(output/'paired_intervals.json',intervals)
    assert len(list((output/'fit_ledger').glob('*.json')))==4
    assert all(sha(path)==value for path,value in protected.items())
    assert all(sha(path)==value for path,value in read(output/'input_hashes.json').items())
    assert all(sha(path)==value for path,value in read(output/'code_hashes.json').items())
    write(output/'completion.json',dict(vector_fits=4,reference_fits=0,production_unchanged=True,frozen_candidate_unchanged=True,
        independent_evaluation=False,historical_availability_verified=False,publishable=False,protocol_exhausted=True))
    print(pd.DataFrame(metrics).query("slice=='pooled'").to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)

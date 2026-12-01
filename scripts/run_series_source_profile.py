"""Information contrast: same series recipe plus prior source map profile."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.experiment_stats import paired_block_intervals
from scripts.baseline_research_models import FitBudget,apply_policy
from scripts.native_baseline_models import rich_replay,swap_rich
from scripts.run_baseline_research import ROOT,sha,write,scalar_metrics
from scripts.run_map_native_missing import read
from scripts.series_source_profile import SCHEMA,ProfileCatBoost,profile_features

BASE=ROOT/'reports/rlin_real_training_20261117_v1/run'
SERIES=ROOT/'reports/series_bo_followup_20261117_v1/run'
AUDIT=ROOT/'reports/model_market_transfer_20261117_v1'


def run(output):
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):raise ValueError('Use new reports output')
    output.mkdir(parents=True,exist_ok=False)
    write(output/'protocol.json',read(AUDIT/'profile_protocol.json'))
    before=read(AUDIT/'protected_before.json');assert all(sha(p)==h for p,h in before.items())
    write(output/'protected_before.json',before)
    inputs=[ROOT/'reports/map_early_labels_20261117_v1/run/history.json',ROOT/'reports/map_result_v1/unified/bundle.json',
        ROOT/'reports/dual_study_20261117_v1/frozen/inputs.json',BASE/'rlin202_true_end_history_dataset.csv',BASE/'source_audit.json']
    write(output/'source_hashes.json',{str(p):sha(p) for p in inputs})
    write(output/'code_hashes.json',{str(p):sha(p) for p in [Path(__file__),ROOT/'scripts/series_source_profile.py',AUDIT/'profile_protocol.json']})
    ledger=FitBudget(output/'fit_ledger',4)
    history=[r for r in read(inputs[0]) if r.get('source_kind')=='rlin_map']
    assert len({r['id'] for r in history})==len(history)==814
    bundle=read(inputs[1]);teams=read(inputs[2])['teams']
    keys={r['id']:r['source_key'] for r in teams}
    canonical={key:r['canonical'] for key,r in bundle['teams'].items() if r.get('canonical') and not r.get('conflict')}
    def identity(team):
        key=keys.get(team,'pandascore:'+str(-team))
        return canonical.get(key,key)
    early=read(BASE/'source_audit.json')['early']
    frozen=read(ROOT/'reports/baseline_research_20261117_v1/run/local_source_snapshot.json')
    source_keys={r['id']:r['source_key'] for r in [*early,*frozen]}
    parents={r['pandascore_id']:'rlin:'+str(r['rlin_id']) for r in bundle['links'] if r['status']=='matched'}
    for r in read(BASE/'source_audit.json')['qualified_rlin']['links']:
        value='rlin:'+str(r['rlin_id']);key=r['pandascore']
        if key in parents and parents[key]!=value:raise ValueError('Conflicting parent link')
        parents[key]=value
    def enrich(frame,series_starts=None):
        values=[]
        for i,r in enumerate(frame.to_dict('records')):
            key=source_keys[r['id']]
            target=dict(start=r['start'],series_start=series_starts[r['id']] if series_starts else r['start'],
                series_id=parents.get(key,key),team_a=identity(r['team_a']),team_b=identity(r['team_b']))
            values.append(profile_features(target,history))
            if (i+1)%1500==0:print('Built source profiles',i+1,'/',len(frame),flush=True)
        result=frame.reset_index(drop=True).copy()
        result=pd.concat([result,pd.DataFrame(values)],axis=1);result['source_profile_schema']=SCHEMA
        return result
    original=pd.read_csv(BASE/'rlin202_true_end_history_dataset.csv',float_precision='round_trip')
    data=enrich(original);data.to_csv(output/'dataset.csv',index=False,float_format='%.17g')
    previous=pd.read_csv(SERIES/'predictions.csv',float_precision='round_trip')
    previous=previous[previous.model=='BT_majority_link/half_CB'].set_index('id')
    btframe=pd.read_csv(BASE/'panda_history_dataset.csv',float_precision='round_trip').set_index('id')
    cbold=pd.read_csv(BASE/'predictions.csv',float_precision='round_trip')
    cbold=cbold[cbold.model=='rlin202_true_end_history/raw'].set_index('id')
    market=pd.read_csv(ROOT/'reports/market_gap_diagnosis_20261117_v1/components.csv',float_precision='round_trip')
    probes=[dict(id=-9000000-i,source_key='profile-probe:'+str(i),team_a=r['team_a'],team_b=r['team_b'],winner=r['team_a'],
        status='finished',best_of=r['best_of'],start=r['asof'],end='2099-01-01T00:00:00Z') for i,r in enumerate(market.to_dict('records'))]
    market['probe_id']=[r['id'] for r in probes]
    for r,probe in zip(market.to_dict('records'),probes):source_keys[probe['id']]=source_keys[r['local_id']]
    subset={r['pandascore'] for r in read(ROOT/'reports/data_expansion_20261117_v1/data_audit.json')['rlin_prior_warmup']['agreeing']}
    marketview=rich_replay([*[r for r in early if r['source_key'] in subset],*frozen,*probes]).set_index('id').loc[market.probe_id].reset_index()
    marketview['team_a']=market.team_a.to_numpy();marketview['team_b']=market.team_b.to_numpy()
    marketdata=enrich(marketview,dict(zip(market.probe_id,market.start)))
    marketdata.to_csv(output/'market_features.csv',index=False,float_format='%.17g')
    rows=[];checks=[]
    for fold,g in previous.groupby('fold',sort=True):
        bo=joblib.load(SERIES/f'fold{fold}_BT_majority_link.joblib');at=pd.Timestamp(bo.cutoff_)
        train=data[pd.to_datetime(data.end,utc=True,format='ISO8601')<at]
        targets=data.set_index('id').loc[g.index]
        ledger.claim('profile_'+str(fold));model=ProfileCatBoost().fit(train,at)
        path=output/f'fold{fold}_profile.joblib';joblib.dump(model,path)
        cb=model.predict(targets);b=btframe.loc[g.index]
        smooth=apply_policy(bo.predict(b),b,'smooth');p=(cb+smooth)/2
        np.testing.assert_allclose((smooth+cbold.loc[g.index].p.to_numpy())/2,g.p,atol=1e-12,rtol=0)
        np.testing.assert_allclose(cb+model.predict(swap_rich(targets)),1,atol=1e-12)
        np.testing.assert_array_equal(cb,joblib.load(path).predict(targets))
        for i,prob in enumerate(p):
            r=g.iloc[i];feature=targets.iloc[i]
            rows.append(dict(kind='full',fold=int(fold),id=int(g.index[i]),start=r.start,y=int(r.y),p_old=float(r.p),p_profile=float(prob),
                p_profile_cb=float(cb[i]),source_maps_a=int(feature.source_score_maps_a),source_maps_b=int(feature.source_score_maps_b),p_market=None))
        positions=np.flatnonzero(market.model_fold.to_numpy()==fold)
        if len(positions):
            forecasts=(model.predict(marketdata.iloc[positions])+market.iloc[positions].p_bt_smooth.to_numpy())/2
            for position,prob in zip(positions,forecasts):
                r=market.iloc[position];feature=marketdata.iloc[position]
                rows.append(dict(kind='market',fold=int(fold),id=int(r.local_id),start=r.start,y=int(r.y),p_old=float(r.p_model),p_profile=float(prob),
                    source_maps_a=int(feature.source_score_maps_a),source_maps_b=int(feature.source_score_maps_b),p_market=float(r.p_market)))
        checks.append(dict(fold=int(fold),cutoff=at,train_ids=train.id.tolist(),validation_ids=g.index.tolist(),
            train_rows=len(train),source_maps=814,serialization_exact=True,swap=True,original_recipe_exact=True))
        print('Profile fold',fold,'complete',flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(output/'predictions.csv',index=False,float_format='%.17g')
    metrics=[];intervals={}
    for kind,group in frame.groupby('kind'):
        for name in ('old','profile'):
            metrics.append(dict(kind=kind,fold='pooled',model=name,**scalar_metrics(group.y,group['p_'+name])))
            for fold,g in group.groupby('fold'):metrics.append(dict(kind=kind,fold=int(fold),model=name,**scalar_metrics(g.y,g['p_'+name])))
        intervals[kind]=paired_block_intervals(group.y,group.p_profile,group.p_old,group.start.str[:10],repeats=2000,seed=42)
        if kind=='market':
            metrics.append(dict(kind=kind,fold='pooled',model='market',**scalar_metrics(group.y,group.p_market)))
            intervals['market_gap']=paired_block_intervals(group.y,group.p_profile,group.p_market,group.start.str[:10],repeats=2000,seed=42)
    assert len(frame[frame.kind=='full'])==466 and len(frame[frame.kind=='market'])==52
    assert all(sha(p)==h for p,h in before.items())
    pd.DataFrame(metrics).to_csv(output/'metrics.csv',index=False)
    write(output/'domain_checks.json',checks);write(output/'paired_intervals.json',intervals)
    write(output/'completion.json',dict(new_CB_fits=4,production_unchanged=True,independent_evaluation=False,publishable=False,
        maps=814,targets_with_both_source_histories=int(((frame.source_maps_a>0)&(frame.source_maps_b>0)&frame.kind.eq('full')).sum())))
    print(pd.DataFrame(metrics).query("fold=='pooled'").to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)

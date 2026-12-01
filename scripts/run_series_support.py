"""Two locked support/online contrasts using frozen fits, no new optimization."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.experiment_stats import paired_block_intervals
from scripts.baseline_research_models import apply_policy, elo_prior
from scripts.native_baseline_models import rich_replay
from scripts.run_baseline_research import ROOT, sha, scalar_metrics, write
from scripts.run_map_native_missing import read
from scripts.series_support_models import OnlineBoState, replay_online, support_probability

BASE=ROOT/'reports/rlin_real_training_20261117_v1/run'
SERIES=ROOT/'reports/series_bo_followup_20261117_v1/run'
AUDIT=ROOT/'reports/model_market_transfer_20261117_v1'


def run(output):
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):raise ValueError('Use a new reports directory')
    output.mkdir(parents=True,exist_ok=False)
    write(output/'protocol.json',read(AUDIT/'protocol.json'))
    protected=read(AUDIT/'protected_before.json')
    assert all(sha(p)==h for p,h in protected.items())
    write(output/'protected_before.json',protected)
    write(output/'code_hashes.json',{str(p):sha(p) for p in [Path(__file__),ROOT/'scripts/series_support_models.py',AUDIT/'protocol.json']})
    btframe=pd.read_csv(BASE/'panda_history_dataset.csv',float_precision='round_trip')
    cbframe=pd.read_csv(BASE/'rlin202_true_end_history_dataset.csv',float_precision='round_trip').set_index('id')
    previous=pd.read_csv(SERIES/'predictions.csv',float_precision='round_trip')
    previous=previous[previous.model=='BT_majority_link/half_CB'].set_index('id')
    cbprevious=pd.read_csv(BASE/'predictions.csv',float_precision='round_trip')
    cbprevious=cbprevious[cbprevious.model=='rlin202_true_end_history/raw'].set_index('id')
    market=pd.read_csv(ROOT/'reports/market_gap_diagnosis_20261117_v1/components.csv',float_precision='round_trip')
    # Market feature replay is independent of the saved smooth/raw algebra.
    frozen=read(ROOT/'reports/baseline_research_20261117_v1/run/local_source_snapshot.json')
    early=read(BASE/'source_audit.json')['early']
    probes=[dict(id=-9000000-i,source_key='support-probe:'+str(i),team_a=r['team_a'],team_b=r['team_b'],winner=r['team_a'],
        status='finished',best_of=r['best_of'],start=r['asof'],end='2099-01-01T00:00:00Z') for i,r in enumerate(market.to_dict('records'))]
    market['probe_id']=[r['id'] for r in probes]
    marketview=rich_replay([*early,*frozen,*probes]).set_index('id')
    allrows=[];checks=[]
    for fold,g in previous.groupby('fold',sort=True):
        model=joblib.load(SERIES/f'fold{fold}_BT_majority_link.joblib')
        cb=joblib.load(BASE/f'fold{fold}_rlin202_true_end_history.joblib')
        cutoff=pd.Timestamp(model.cutoff_)
        past=btframe[(pd.to_datetime(btframe.end,utc=True,format='ISO8601')<cutoff)&btframe.tier.isin(['S','A','B'])]
        state=OnlineBoState(model,past)
        tasks=[]
        for i,r in g.iterrows():
            row=btframe.set_index('id').loc[[i]]
            c=cbframe.loc[[i]]
            cp=float(cb.predict(c)[0]);np.testing.assert_allclose(cp,cbprevious.loc[i].p,atol=1e-12,rtol=0)
            raw=float(model.predict(row)[0]);prior=float(elo_prior(row)[0])
            old=float((apply_policy(np.array([raw]),row,'smooth')[0]+cp)/2)
            np.testing.assert_allclose(old,r.p,atol=1e-12,rtol=0)
            tasks.append(dict(key='full:'+str(i),kind='full',id=int(i),as_of=r.start,start=r.start,y=int(r.y),
                team_a=int(row.team_a.iloc[0]),team_b=int(row.team_b.iloc[0]),best_of=int(row.best_of.iloc[0]),
                raw=raw,prior=prior,p_cb=cp,p_old=old,p_market=None))
        for r in market[market.model_fold==fold].to_dict('records'):
            row=marketview.loc[[r['probe_id']]].assign(team_a=r['team_a'],team_b=r['team_b'])
            raw=float(model.predict(row)[0]);prior=float(elo_prior(row)[0])
            old=float((apply_policy(np.array([raw]),row,'smooth')[0]+r['p_cb'])/2)
            np.testing.assert_allclose(old,r['p_model'],atol=1e-12,rtol=0)
            tasks.append(dict(key='market:'+str(r['local_id']),kind='market',id=r['local_id'],as_of=r['asof'],start=r['start'],
                y=r['y'],team_a=r['team_a'],team_b=r['team_b'],best_of=r['best_of'],raw=raw,prior=prior,p_cb=r['p_cb'],p_old=old,p_market=r['p_market']))
        updates=btframe[(pd.to_datetime(btframe.end,utc=True,format='ISO8601')>=cutoff)&btframe.tier.isin(['S','A','B'])].to_dict('records')
        online,snapshots=replay_online(model,past,updates,tasks)
        joblib.dump(state,output/f'fold{fold}_initial.joblib')
        path=output/f'fold{fold}_online.joblib';joblib.dump(online,path)
        reloaded=joblib.load(path)
        final=max(pd.Timestamp(r['as_of']) for r in tasks)+pd.Timedelta(seconds=1)
        for task in tasks:
            a,b,bo=task['team_a'],task['team_b'],task['best_of']
            initial=state.support(a,b);current=snapshots[task['key']]
            np.testing.assert_allclose(online.predict(a,b,bo,final)+online.predict(b,a,bo,final),1,atol=1e-12)
            assert online.predict(a,b,bo,final)==reloaded.predict(a,b,bo,final)
            support=support_probability(task['raw'],task['prior'],*initial)
            dynamic=support_probability(current['raw'],task['prior'],*current['support'])
            row=dict(**task,fold=int(fold),support_a=initial[0],support_b=initial[1],online_support_a=current['support'][0],
                online_support_b=current['support'][1],p_online_raw=current['raw'],p_support_raw=support,p_online_smooth=dynamic,
                p_support_only=(support+task['p_cb'])/2,p_online_support=(dynamic+task['p_cb'])/2)
            allrows.append(row)
        checks.append(dict(fold=int(fold),initial_rows=len(past),initial_vocab=len(state.means),new_results=len(online.seen)-len(state.seen),
            old_recipe_reconstructed=True,swap=True,reload_exact=True,train_ids=past.id.tolist(),last_update=online.last_end))
        print('Completed support/online fold',fold,'tasks',len(tasks),'new_results',checks[-1]['new_results'],flush=True)
    frame=pd.DataFrame(allrows)
    frame.to_csv(output/'predictions.csv',index=False,float_format='%.17g')
    metrics=[];intervals={}
    for kind,group in frame.groupby('kind'):
        for name in ('old','support_only','online_support'):
            metrics.append(dict(kind=kind,fold='pooled',model=name,**scalar_metrics(group.y,group['p_'+name])))
            for fold,part in group.groupby('fold'):
                metrics.append(dict(kind=kind,fold=int(fold),model=name,**scalar_metrics(part.y,part['p_'+name])))
            if name!='old':
                intervals[kind+':'+name]=paired_block_intervals(group.y,group['p_'+name],group.p_old,group.start.str[:10],repeats=2000,seed=42)
        if kind=='market':
            metrics.append(dict(kind=kind,fold='pooled',model='market',**scalar_metrics(group.y,group.p_market)))
            for name in ('old','support_only','online_support'):
                intervals['market_gap:'+name]=paired_block_intervals(group.y,group['p_'+name],group.p_market,group.start.str[:10],repeats=2000,seed=42)
    assert len(frame[frame.kind=='full'])==466 and len(frame[frame.kind=='market'])==52
    assert all(sha(p)==h for p,h in protected.items())
    pd.DataFrame(metrics).to_csv(output/'metrics.csv',index=False)
    write(output/'paired_intervals.json',intervals);write(output/'domain_checks.json',checks)
    write(output/'completion.json',dict(new_classifier_fits=0,new_strength_optimizations=0,policies=2,
        production_unchanged=True,independent_evaluation=False,publishable=False))
    print(pd.DataFrame(metrics).query("fold=='pooled'").to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)

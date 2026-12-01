"""One locked residual architecture; eight new fits, isolated from production."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from cs2_predictor.experiment_stats import paired_block_intervals
from scripts.baseline_research_models import FitBudget
from scripts.bo_offset_models import OffsetCatBoost,attach_prior
from scripts.native_baseline_models import rich_replay,swap_rich
from scripts.run_baseline_research import ROOT,sha,write,scalar_metrics
from scripts.run_map_native_missing import read
from scripts.series_bo_models import BoTeamModel

BASE=ROOT/'reports/rlin_real_training_20261117_v1/run'
SERIES=ROOT/'reports/series_bo_followup_20261117_v1/run'
AUDIT=ROOT/'reports/model_market_transfer_20261117_v1'


def run(output):
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):raise ValueError('Use new reports output')
    output.mkdir(parents=True,exist_ok=False)
    protocol=read(AUDIT/'offset_protocol.json');write(output/'protocol.json',protocol)
    before=read(AUDIT/'protected_before.json');assert all(sha(p)==h for p,h in before.items())
    write(output/'protected_before.json',before)
    write(output/'code_hashes.json',{str(p):sha(p) for p in [Path(__file__),ROOT/'scripts/bo_offset_models.py',AUDIT/'offset_protocol.json']})
    ledger=FitBudget(output/'fit_ledger',8)
    features=pd.read_csv(BASE/'rlin202_true_end_history_dataset.csv',float_precision='round_trip')
    strength=pd.read_csv(BASE/'panda_history_dataset.csv',float_precision='round_trip')
    strength_index=strength.set_index('id')
    sab=strength[strength.tier.isin(['S','A','B'])]
    def past(at):return sab[pd.to_datetime(sab.end,utc=True,format='ISO8601')<pd.Timestamp(at)].copy()
    models=[]
    for month in (2,3,4,5):
        cutoff=f'2026-{month:02d}-12T19:36:16.664493+00:00'
        training=past(cutoff);ledger.claim('prior_'+str(month))
        model=BoTeamModel().fit(training,cutoff)
        joblib.dump(model,output/f'prior_month{month}.joblib')
        models.append((pd.Timestamp(cutoff),model,training))
        print('Fitted chronological BO prior',cutoff,'rows',len(training),flush=True)
    for fold in range(1,5):
        model=joblib.load(SERIES/f'fold{fold}_BT_majority_link.joblib')
        models.append((pd.Timestamp(model.cutoff_),model,past(model.cutoff_)))
    starts=pd.to_datetime(features.start,utc=True,format='ISO8601')
    indices=np.searchsorted(np.array([r[0].value for r in models]),starts.astype('int64').to_numpy(),side='left')-1
    chunks=[]
    for index in np.unique(indices):
        block=features.loc[indices==index].reset_index(drop=True)
        view=strength_index.loc[block.id].reset_index()
        model,training=(None,pd.DataFrame()) if index<0 else models[index][1:]
        chunks.append(attach_prior(block,view,model,training))
    data=pd.concat(chunks,ignore_index=True).sort_values(['start','id']).reset_index(drop=True)
    assert len(data)==len(features) and data.id.is_unique
    data.to_csv(output/'oof_dataset.csv',index=False,float_format='%.17g')
    previous=pd.read_csv(SERIES/'predictions.csv',float_precision='round_trip')
    previous=previous[previous.model=='BT_majority_link/half_CB'].set_index('id')
    market=pd.read_csv(ROOT/'reports/market_gap_diagnosis_20261117_v1/components.csv',float_precision='round_trip')
    probes=[dict(id=-9000000-i,source_key='offset-probe:'+str(i),team_a=r['team_a'],team_b=r['team_b'],winner=r['team_a'],
        status='finished',best_of=r['best_of'],start=r['asof'],end='2099-01-01T00:00:00Z') for i,r in enumerate(market.to_dict('records'))]
    market['probe_id']=[r['id'] for r in probes]
    frozen=read(ROOT/'reports/baseline_research_20261117_v1/run/local_source_snapshot.json')
    early=read(BASE/'source_audit.json')['early']
    subset={r['pandascore'] for r in read(ROOT/'reports/data_expansion_20261117_v1/data_audit.json')['rlin_prior_warmup']['agreeing']}
    market_cb=rich_replay([*[r for r in early if r['source_key'] in subset],*frozen,*probes]).set_index('id')
    market_strength=rich_replay([*early,*frozen,*probes]).set_index('id')
    rows=[];checks=[]
    for fold,g in previous.groupby('fold',sort=True):
        at,prior,prior_training=models[3+fold]
        train=data[pd.to_datetime(data.end,utc=True,format='ISO8601')<at].copy()
        targets=features.set_index('id').loc[g.index].reset_index()
        targets=attach_prior(targets,strength_index.loc[g.index].reset_index(),prior,prior_training)
        ledger.claim('offset_'+str(fold));model=OffsetCatBoost().fit(train,at)
        path=output/f'fold{fold}_offset.joblib';joblib.dump(model,path)
        p=model.predict(targets)
        np.testing.assert_array_equal(p,joblib.load(path).predict(targets))
        np.testing.assert_allclose(p+model.predict(swap_rich(targets)),1,atol=1e-12)
        for i,prob in enumerate(p):
            r=g.iloc[i]
            rows.append(dict(kind='full',fold=int(fold),id=int(g.index[i]),start=r.start,y=int(r.y),p_old=float(r.p),
                p_offset=float(prob),p_half_offset=float((prob+r.p)/2),p_market=None))
        m=market[market.model_fold==fold]
        if len(m):
            cbblock=market_cb.loc[m.probe_id].reset_index()
            btblock=market_strength.loc[m.probe_id].reset_index()
            for block in (cbblock,btblock):
                block['team_a']=m.team_a.to_numpy();block['team_b']=m.team_b.to_numpy()
            block=attach_prior(cbblock,btblock,prior,prior_training)
            np.testing.assert_allclose((expit(block.bt_logit.to_numpy())+m.p_cb.to_numpy())/2,m.p_model.to_numpy(),atol=1e-12,rtol=0)
            forecasts=model.predict(block)
            for r,prob in zip(m.to_dict('records'),forecasts):
                rows.append(dict(kind='market',fold=int(fold),id=r['local_id'],start=r['start'],y=r['y'],p_old=r['p_model'],
                    p_offset=float(prob),p_half_offset=float((prob+r['p_model'])/2),p_market=r['p_market']))
        checks.append(dict(fold=int(fold),cutoff=at,train_rows=len(train),train_ids=train.id.tolist(),validation_ids=g.index.tolist(),
            reload_exact=True,swap=True,prior_cutoffs_strict=True,source_rows_no_duplicate=True))
        print('Offset fold',fold,'complete; train',len(train),'targets',len(g),flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(output/'predictions.csv',index=False,float_format='%.17g')
    metrics=[];intervals={}
    for kind,group in frame.groupby('kind'):
        for name in ('old','offset','half_offset'):
            metrics.append(dict(kind=kind,fold='pooled',model=name,**scalar_metrics(group.y,group['p_'+name])))
            for fold,g in group.groupby('fold'):metrics.append(dict(kind=kind,fold=int(fold),model=name,**scalar_metrics(g.y,g['p_'+name])))
            if name!='old':intervals[kind+':'+name]=paired_block_intervals(group.y,group['p_'+name],group.p_old,group.start.str[:10],repeats=2000,seed=42)
        if kind=='market':
            metrics.append(dict(kind=kind,fold='pooled',model='market',**scalar_metrics(group.y,group.p_market)))
            for name in ('offset','half_offset'):
                intervals['market_gap:'+name]=paired_block_intervals(group.y,group['p_'+name],group.p_market,group.start.str[:10],repeats=2000,seed=42)
    assert len(frame[frame.kind=='full'])==466 and len(frame[frame.kind=='market'])==52
    assert all(sha(p)==h for p,h in before.items())
    pd.DataFrame(metrics).to_csv(output/'metrics.csv',index=False)
    write(output/'domain_checks.json',checks);write(output/'paired_intervals.json',intervals)
    write(output/'completion.json',dict(new_BO_fits=4,new_CB_fits=4,production_unchanged=True,independent_evaluation=False,publishable=False))
    print(pd.DataFrame(metrics).query("fold=='pooled'").to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)

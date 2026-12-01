"""Fixed group-mass contrast; same current features and validation cohort."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.experiment_stats import paired_block_intervals
from cs2_predictor.symmetric import RAW_COLUMNS
from scripts.baseline_research_models import FitBudget,apply_policy
from scripts.native_baseline_models import NativeCatBoost,EXTRA,swap_rich
from scripts.population_mass import low_tier_weight
from scripts.run_baseline_research import ROOT,sha,write,scalar_metrics
from scripts.run_map_native_missing import read

BASE=ROOT/'reports/rlin_real_training_20261117_v1/run'
SERIES=ROOT/'reports/series_bo_followup_20261117_v1/run'
AUDIT=ROOT/'reports/model_market_transfer_20261117_v1'


def run(output):
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):raise ValueError('Use new reports output')
    output.mkdir(parents=True,exist_ok=False)
    write(output/'protocol.json',read(AUDIT/'population_protocol.json'))
    before=read(AUDIT/'protected_before.json');assert all(sha(p)==h for p,h in before.items())
    write(output/'protected_before.json',before)
    write(output/'code_hashes.json',{str(p):sha(p) for p in [Path(__file__),ROOT/'scripts/population_mass.py',AUDIT/'population_protocol.json']})
    ledger=FitBudget(output/'fit_ledger',4)
    data=pd.read_csv(BASE/'rlin202_true_end_history_dataset.csv',float_precision='round_trip')
    btframe=pd.read_csv(BASE/'panda_history_dataset.csv',float_precision='round_trip').set_index('id')
    cbprevious=pd.read_csv(BASE/'predictions.csv',float_precision='round_trip')
    cbprevious=cbprevious[cbprevious.model=='rlin202_true_end_history/raw'].set_index('id')
    previous=pd.read_csv(SERIES/'predictions.csv',float_precision='round_trip')
    previous=previous[previous.model=='BT_majority_link/half_CB'].set_index('id')
    market=pd.read_csv(ROOT/'reports/market_gap_diagnosis_20261117_v1/components.csv',float_precision='round_trip')
    market['probe_id']=[-9000000-i for i in range(len(market))]
    # This stored view has exact current CB raw/rich inputs at the market cutoff.
    # NativeFeatures('rich') never reads its extra source-profile columns.
    mpath=AUDIT/'profile_run/market_features.csv'
    marketview=pd.read_csv(mpath,float_precision='round_trip').set_index('id')
    write(output/'source_hashes.json',{str(p):sha(p) for p in [mpath,BASE/'rlin202_true_end_history_dataset.csv']})
    rows=[];checks=[]
    for fold,g in previous.groupby('fold',sort=True):
        bo=joblib.load(SERIES/f'fold{fold}_BT_majority_link.joblib');at=pd.Timestamp(bo.cutoff_)
        training=data[pd.to_datetime(data.end,utc=True,format='ISO8601')<at].copy()
        spec=dict(name='rlin202_group_mass25',features='rich',low_weight=low_tier_weight(training),depth=2)
        ledger.claim('group_mass_'+str(fold));model=NativeCatBoost(spec).fit(training,at)
        model.population_policy_='target_mass80_lower_mass20_v1'
        path=output/f'fold{fold}_population.joblib';joblib.dump(model,path)
        targets=data.set_index('id').loc[g.index];cb=model.predict(targets)
        b=btframe.loc[g.index];smooth=apply_policy(bo.predict(b),b,'smooth')
        np.testing.assert_allclose((smooth+cbprevious.loc[g.index].p.to_numpy())/2,g.p,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(cb,joblib.load(path).predict(targets))
        for best_of in (1,3,5):
            probe=targets.assign(best_of=best_of)
            np.testing.assert_allclose(model.predict(probe)+model.predict(swap_rich(probe)),1,atol=1e-12)
        cold=targets.iloc[:3].copy();cold[RAW_COLUMNS]=np.nan;cold['history_count']=0
        for name in EXTRA:cold[name+'_a']=cold[name+'_b']=0
        np.testing.assert_allclose(model.predict(cold),.5,atol=1e-12)
        for i,prob in enumerate((cb+smooth)/2):
            r=g.iloc[i]
            rows.append(dict(kind='full',fold=int(fold),id=int(g.index[i]),start=r.start,y=int(r.y),p_old=float(r.p),
                p_population=float(prob),p_cb=float(cb[i]),p_market=None))
        m=market[market.model_fold==fold]
        if len(m):
            block=marketview.loc[m.probe_id]
            control=joblib.load(BASE/f'fold{fold}_rlin202_true_end_history.joblib')
            np.testing.assert_allclose(control.predict(block),m.p_cb.to_numpy(),atol=1e-12,rtol=0)
            forecasts=(model.predict(block)+m.p_bt_smooth.to_numpy())/2
            for r,prob in zip(m.to_dict('records'),forecasts):
                rows.append(dict(kind='market',fold=int(fold),id=r['local_id'],start=r['start'],y=r['y'],p_old=r['p_model'],
                    p_population=float(prob),p_market=r['p_market']))
        checks.append(dict(fold=int(fold),cutoff=at,train_rows=len(training),train_ids=training.id.tolist(),validation_ids=g.index.tolist(),
            target_count=int(training.tier.isin(['S','A','B']).sum()),lower_count=int(training.tier.isin(['C','D']).sum()),
            low_row_weight=spec['low_weight'],target_weight_fraction=.8,serialization_exact=True,swap_BO135=True,cold_neutral=True,old_recipe_exact=True))
        print('Population fold',fold,'complete; lower row weight',spec['low_weight'],flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(output/'predictions.csv',index=False,float_format='%.17g')
    metrics=[];intervals={}
    for kind,group in frame.groupby('kind'):
        for name in ('old','population'):
            metrics.append(dict(kind=kind,fold='pooled',model=name,**scalar_metrics(group.y,group['p_'+name])))
            for fold,g in group.groupby('fold'):metrics.append(dict(kind=kind,fold=int(fold),model=name,**scalar_metrics(g.y,g['p_'+name])))
        intervals[kind]=paired_block_intervals(group.y,group.p_population,group.p_old,group.start.str[:10],repeats=2000,seed=42)
        if kind=='market':
            metrics.append(dict(kind=kind,fold='pooled',model='market',**scalar_metrics(group.y,group.p_market)))
            intervals['market_gap']=paired_block_intervals(group.y,group.p_population,group.p_market,group.start.str[:10],repeats=2000,seed=42)
    assert len(frame[frame.kind=='full'])==466 and len(frame[frame.kind=='market'])==52
    assert all(sha(p)==h for p,h in before.items())
    pd.DataFrame(metrics).to_csv(output/'metrics.csv',index=False)
    write(output/'domain_checks.json',checks);write(output/'paired_intervals.json',intervals)
    write(output/'completion.json',dict(new_CB_fits=4,production_unchanged=True,independent_evaluation=False,publishable=False))
    print(pd.DataFrame(metrics).query("fold=='pooled'").to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)

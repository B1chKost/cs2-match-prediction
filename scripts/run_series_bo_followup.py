"""Two locked series-target contrasts; no fit or reuse of map labels."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.experiment_stats import paired_block_intervals
from scripts.baseline_research_models import FitBudget, temporal_split, apply_policy
from scripts.native_baseline_models import swap_rich
from scripts.run_baseline_research import ROOT,sha,scalar_metrics
from scripts.run_map_native_missing import read,write
from scripts.series_bo_models import BoTeamModel
from scripts.team_strength_models import TeamStrengthModel

OUT=ROOT/'reports/series_bo_followup_20261117_v1'
BASE=ROOT/'reports/rlin_real_training_20261117_v1/run'


def run(output):
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):raise ValueError('Use reports output')
    output.mkdir(parents=True,exist_ok=False)
    protected=[ROOT/'data/cs2.db',*sorted((ROOT/'artifacts').rglob('*.joblib')),
        *sorted((ROOT/'cs2_predictor').glob('*.py')),BASE/'panda_history_dataset.csv',BASE/'predictions.csv',
        OUT/'protocol.json',ROOT/'scripts/series_bo_models.py',Path(__file__)]
    before={str(p):sha(p) for p in protected};write(output/'protected_before.json',before)
    write(output/'protocol.json',read(OUT/'protocol.json'))
    frame=pd.read_csv(BASE/'panda_history_dataset.csv',float_precision='round_trip')
    previous=pd.read_csv(BASE/'predictions.csv',float_precision='round_trip')
    best=previous[previous.model=='rlin202_true_end_history/half_newBT'].set_index('id')
    oldbt=previous[previous.model=='new_BT'].set_index('id')
    cb=previous[previous.model=='rlin202_true_end_history/raw'].set_index('id')
    boundaries=read(ROOT/'reports/baseline_research_20261117_v1/run/protocol.json')['fold_boundaries']
    assert frame.best_of.isin([1,3,5]).all()
    ledger=FitBudget(output/'fit_ledger',8)
    predictions,metrics,checks=[],[],[]
    for fold,(start,end) in enumerate(zip(boundaries,boundaries[1:]),1):
        train,val=temporal_split(frame,start,end)
        train=train[train.tier.isin(['S','A','B'])]
        val=val[val.id.isin(best.index)].copy()
        ids=val.id.to_numpy();np.testing.assert_array_equal(val.y,best.loc[ids].y)
        forecasts=dict(old_best=best.loc[ids].p.to_numpy(),BT_C1_previous=oldbt.loc[ids].p.to_numpy())
        for name in ('BT_decay90','BT_majority_link'):
            ledger.claim(f'{fold}_{name}')
            model=(TeamStrengthModel(decay90=True) if name=='BT_decay90' else BoTeamModel()).fit(train,start)
            model.target_unit_='series'
            path=output/f'fold{fold}_{name}.joblib';joblib.dump(model,path)
            raw=model.predict(val)
            np.testing.assert_array_equal(raw,joblib.load(path).predict(val))
            np.testing.assert_allclose(raw+model.predict(swap_rich(val)),1,atol=1e-12)
            for bo in (1,3,5):
                probe=val.assign(best_of=bo)
                np.testing.assert_allclose(model.predict(probe)+model.predict(swap_rich(probe)),1,atol=1e-12)
            cold=val.assign(team_a=-999999991,team_b=-999999992)
            np.testing.assert_allclose(model.predict(cold),.5,atol=1e-12)
            smooth=apply_policy(raw,val,'smooth')
            forecasts[name+'/raw']=apply_policy(raw,val,'raw')
            forecasts[name+'/smooth']=smooth
            forecasts[name+'/half_CB']=(smooth+cb.loc[ids].p.to_numpy())/2
            checks.append(dict(fold=fold,model=name,train_ids=train.id.tolist(),validation_ids=ids.tolist(),
                train_rows=len(train),cutoff=start,reload_exact=True,swap=True,cold=True,
                optimizer_iterations=getattr(model,'optimization_iterations_',None)))
        for name,p in forecasts.items():
            metrics.append(dict(fold=fold,model=name,**scalar_metrics(val.y,p)))
            predictions.extend(dict(fold=fold,id=int(i),start=s,y=int(y),model=name,p=float(prob))
                for i,s,y,prob in zip(ids,val.start,val.y,p))
        print(f'Series fold {fold}/4 complete, train={len(train)}, validation={len(val)}',flush=True)
    predictions=pd.DataFrame(predictions)
    predictions.to_csv(output/'predictions.csv',index=False,float_format='%.17g')
    pd.DataFrame(metrics).to_csv(output/'fold_metrics.csv',index=False)
    pooled=[dict(model=name,**scalar_metrics(g.y,g.p)) for name,g in predictions.groupby('model',sort=False)]
    pd.DataFrame(pooled).to_csv(output/'pooled_metrics.csv',index=False)
    intervals={name:paired_block_intervals(g.y,g.p,best.loc[g.id].p,g.start.str[:10],repeats=2000,seed=42)
        for name,g in predictions.groupby('model',sort=False) if name!='old_best'}
    write(output/'paired_intervals.json',intervals);write(output/'domain_checks.json',checks)
    assert all(sha(p)==h for p,h in before.items())
    write(output/'completion.json',dict(status='complete',target='series',strength_fits=8,
        production_unchanged=True,old_test_scored=False,publishable=False))
    print(pd.DataFrame(pooled).sort_values('log_loss').to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)

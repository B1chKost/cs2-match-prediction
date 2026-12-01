"""Sparse Bradley-Terry research on a fixed local snapshot, never production."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.experiment_stats import paired_block_intervals
from scripts.baseline_research_models import temporal_split,apply_policy,elo_prior,FitBudget
from scripts.run_baseline_research import ROOT,scalar_metrics,write,sha
from scripts.team_strength_models import TeamStrengthModel,team_matrix


def run(source,output):
    source,output=Path(source),Path(output)
    output.mkdir(parents=True,exist_ok=False)
    protocol_path=ROOT/'reports/baseline_research_20261117_v1/team_strength_protocol.json'
    protocol=json.loads(protocol_path.read_text())
    write(output/'protocol.json',protocol)
    records=pd.DataFrame(json.loads((source/'local_source_snapshot.json').read_text()))
    records['y']=(records.winner==records.team_a).astype(int)
    endpoints=records[['id','team_a','team_b']]
    frozen=pd.read_csv(source/'frozen_SAB.csv',float_precision='round_trip').merge(endpoints,on='id',validate='one_to_one')
    expanded=pd.read_csv(source/'all_tier_history_SAB_labels.csv',float_precision='round_trip').merge(endpoints,on='id',validate='one_to_one')
    populations=dict(SAB=(frozen,frozen),all_tier=(records,expanded))
    boundaries=json.loads((source/'protocol.json').read_text())['fold_boundaries']
    ledger=FitBudget(output/'fit_ledger',protocol['fit_budget'])
    predictions,choices,checks=[],[],[]
    for regime,(population,targets) in populations.items():
        for fold,(start,end) in enumerate(zip(boundaries,boundaries[1:]),1):
            past,_=temporal_split(population,start,end)
            _,validation=temporal_split(targets,start,end)
            inner_start=pd.Timestamp(start)-pd.Timedelta(days=14)
            inner_train,_=temporal_split(past,inner_start,start)
            _,inner_val=temporal_split(targets,inner_start,start)
            inner={'elo':elo_prior(inner_val),'constant':np.full(len(inner_val),.5)}
            outer={'elo':elo_prior(validation),'constant':np.full(len(validation),.5)}
            raw_predictions=[]
            for spec in protocol['candidates']:
                name=spec['name']
                ledger.claim(f'{regime}_{fold}_{name}_inner')
                model=TeamStrengthModel(spec['C'],spec['decay90']).fit(inner_train,inner_start)
                ip=model.predict(inner_val)
                ledger.claim(f'{regime}_{fold}_{name}_outer')
                model=TeamStrengthModel(spec['C'],spec['decay90']).fit(past,start)
                p=model.predict(validation)
                raw_predictions.append(p)
                path=output/f'{regime}_{fold}_{name}.joblib'
                joblib.dump(model,path)
                np.testing.assert_array_equal(p,joblib.load(path).predict(validation))
                reverse=validation.assign(team_a=validation.team_b,team_b=validation.team_a)
                residual=float(np.abs(p+model.predict(reverse)-1).max())
                np.testing.assert_allclose(residual,0,atol=1e-12)
                unknown=validation.iloc[:1].assign(team_a=-1,team_b=-2)
                np.testing.assert_allclose(model.predict(unknown),.5,atol=1e-12)
                checks.append(dict(regime=regime,fold=fold,model=name,train_rows=len(past),teams=len(model.teams_),
                                   swap_max=residual,serialization_exact=True,cold_neutral=True))
                for policy in ('raw','smooth'):
                    inner[name+'/'+policy]=apply_policy(ip,inner_val,policy)
                    outer[name+'/'+policy]=apply_policy(p,validation,policy)
            winner=min(inner,key=lambda key:(scalar_metrics(inner_val.y,inner[key])['log_loss'],key))
            outer['nested_selected']=outer[winner]
            outer['mean4_raw']=np.clip(np.mean(raw_predictions,axis=0),.01,.99)
            outer['half_elo_half_mean4']=.5*outer['elo']+.5*outer['mean4_raw']
            choices.append(dict(regime=regime,fold=fold,selected=winner,train=len(past),inner=len(inner_val),
                                outer_ll=scalar_metrics(validation.y,outer['nested_selected'])['log_loss']))
            for name,p in outer.items():
                predictions.extend(dict(regime=regime,fold=fold,model=name,id=int(i),start=s,y=int(y),p=float(prob))
                    for i,s,y,prob in zip(validation.id,validation.start,validation.y,p))
            print(regime,fold,winner,choices[-1]['outer_ll'],flush=True)
    frame=pd.DataFrame(predictions)
    frame.to_csv(output/'predictions.csv',index=False,float_format='%.17g')
    pd.DataFrame(choices).to_csv(output/'selection.csv',index=False)
    pd.DataFrame(checks).to_csv(output/'domain_checks.csv',index=False)
    scores=[]
    reference=frame[(frame.regime=='SAB')&(frame.model=='elo')].set_index('id')
    intervals={}
    for (regime,name),group in frame.groupby(['regime','model']):
        scores.append(dict(regime=regime,model=name,**scalar_metrics(group.y,group.p)))
        if name in ('nested_selected','mean4_raw','half_elo_half_mean4'):
            group=group.set_index('id').loc[reference.index]
            intervals[regime+'/'+name]=paired_block_intervals(group.y,group.p,reference.p,group.start.str[:10],repeats=2000,seed=42)
    pd.DataFrame(scores).to_csv(output/'metrics.csv',index=False)
    write(output/'intervals.json',intervals)
    write(output/'completion.json',dict(new_fits=len(list((output/'fit_ledger').glob('*.json'))),publishable=False,
          source_sha256=sha(source/'local_source_snapshot.json'),protocol_sha256=sha(protocol_path),code_sha256=sha(Path(__file__)),
          model_code_sha256=sha(ROOT/'scripts/team_strength_models.py')))
    print(pd.DataFrame(scores).sort_values(['regime','log_loss']).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    run(args.source,args.output)

"""Locked next-stage temporal experiment; no production writes or future test."""
from collections import Counter,defaultdict
import argparse
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
import re
import sqlite3

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit

from cs2_predictor.experiment_stats import paired_block_intervals
from cs2_predictor.map_data import HISTORY_ID_REPAIRS
from scripts.baseline_research_models import FitBudget,temporal_split,apply_policy,temperature,fit_temperature
from scripts.native_baseline_models import NativeCatBoost,rich_replay,swap_rich,convex_weights
from scripts.team_strength_models import TeamStrengthModel
from scripts.run_baseline_research import ROOT,scalar_metrics,write,sha

BASE=ROOT/'reports/baseline_research_20261117_v1/run'
PROTOCOL=ROOT/'reports/baseline_next_20261117_v1/protocol.json'


def earlier_series():
    """Separate retrospective metadata-only experiment, never event features."""
    with sqlite3.connect((ROOT/'data/cs2.db').resolve().as_uri()+'?mode=ro',uri=True) as db:
        db.execute('PRAGMA query_only=ON')
        teams=db.execute('SELECT id,source_key,name FROM teams').fetchall()
    norm=lambda name:re.sub(r'[^a-z0-9]','',str(name).casefold())
    lookup=defaultdict(set)
    by_source={source:i for i,source,name in teams}
    for i,source,name in teams:
        if source.startswith('pandascore:'):
            lookup[norm(name)].add(i)
    for source,(name,alias,_) in HISTORY_ID_REPAIRS.items():
        if source in by_source:
            lookup[norm(name)].add(by_source[source])
            lookup[norm(alias)].add(by_source[source])
    catalogs=json.loads((ROOT/'reports/rlin_archive_v1/catalog/catalogs.json').read_text())
    accepted,reasons,seen=[],Counter(),set()
    for c in catalogs:
        for s in c['series']:
            if not s.get('matchTime') or s['matchTime']>=pd.Timestamp('2026-05-01T00:00Z').timestamp():
                continue
            if s['id'] in seen:
                continue
            seen.add(s['id'])
            a,b=norm(s.get('team1')),norm(s.get('team2'))
            winner=norm(s.get('winner'))
            bo=s.get('bestOf')
            score=[s.get('score1'),s.get('score2')]
            names=[norm(m.get('winner')) for m in s.get('maps',[])]
            if len(lookup[a])!=1 or len(lookup[b])!=1 or lookup[a]==lookup[b]:
                reasons['unconfirmed_team_mapping']+=1;continue
            if bo not in (1,3,5) or not all(isinstance(x,int) and x>=0 for x in score) or max(score)!=(bo+1)//2 or score[0]==score[1]:
                reasons['invalid_series_score']+=1;continue
            if winner!=(a if score[0]>score[1] else b) or names.count(a)!=score[0] or names.count(b)!=score[1] or len(names)!=sum(score):
                reasons['series_map_named_winner_conflict']+=1;continue
            start=datetime.fromtimestamp(s['matchTime'],timezone.utc)
            available=start+timedelta(hours=48)
            ia,ib=next(iter(lookup[a])),next(iter(lookup[b]))
            accepted.append(dict(id=-int(s['id']),source_key='rlin-early-series:'+s['id'],start=start.isoformat(),end=available.isoformat(),
                actual_end=None,availability_assumption='start_plus48h_research_proxy',historical_availability_verified=False,
                status='finished',winner=ia if winner==a else ib,team_a=ia,team_b=ib,best_of=bo,tier='R'))
    return accepted,dict(reasons)


def bt_columns(model,population,frame):
    result=frame.copy()
    if model is None:
        result['bt_logit']=0.
        result['bt_support_a']=0.
        result['bt_support_b']=0.
    else:
        result['bt_logit']=logit(np.clip(model.predict(frame),1e-6,1-1e-6))
        counts=Counter([*population.team_a,*population.team_b])
        for side in ('a','b'):
            result['bt_support_'+side]=[counts[x] for x in frame['team_'+side]]
    return result


def run(output):
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):
        raise ValueError('Use a new reports output')
    output.mkdir(parents=True,exist_ok=False)
    protocol=json.loads(PROTOCOL.read_text())
    write(output/'protocol.json',protocol)
    protected=[ROOT/'data/cs2.db',*sorted((ROOT/'artifacts').rglob('*.joblib')),*sorted((ROOT/'cs2_predictor').glob('*.py')),
        BASE/'local_source_snapshot.json',BASE/'validation_predictions.csv',ROOT/'scripts/native_baseline_models.py',Path(__file__),PROTOCOL]
    before={str(p):sha(p) for p in protected}
    write(output/'protected_before.json',before)
    ledger=FitBudget(output/'fit_ledger',62)
    records=json.loads((BASE/'local_source_snapshot.json').read_text())
    source=pd.DataFrame(records)
    extras=source[['id','team_a','team_b','tier']]
    rich=rich_replay(records).merge(extras,on='id',validate='one_to_one')
    existing=pd.read_csv(BASE/'all_tier_history_all_tier_labels.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(rich.set_index('id')[existing.columns.drop('id')].sort_index(),existing.set_index('id').sort_index(),check_exact=False,atol=1e-12,rtol=1e-12)
    early,reasons=earlier_series()
    warm=rich_replay([*early,*records]).merge(pd.DataFrame([*early,*records])[['id','team_a','team_b','tier']],on='id',validate='one_to_one')
    write(output/'early_series.json',dict(rows=early,rejected=reasons,admitted=len(early),event_features_used=False,provenance='retrospective source consensus only'))
    boundaries=json.loads((BASE/'protocol.json').read_text())['fold_boundaries']
    grid=list(pd.date_range('2026-05-12T00:00Z',pd.Timestamp(boundaries[-1]),freq='14D'))
    oof=[]
    for i,at in enumerate(grid):
        end=grid[i+1] if i+1<len(grid) else pd.Timestamp(boundaries[-1])
        past,_=temporal_split(rich,at,end)
        starts=pd.to_datetime(rich.start,utc=True,format='ISO8601')
        block=rich[(starts>=at)&(starts<end)]
        if not len(block):continue
        model=None
        if len(past)>=30 and past.y.nunique()==2:
            ledger.claim(f'bt_oof_{i}')
            model=TeamStrengthModel().fit(past,at)
            joblib.dump(model,output/f'bt_oof_{i}.joblib')
        augmented=bt_columns(model,past,block)
        oof.append(augmented[['id','bt_logit','bt_support_a','bt_support_b']])
    rich=rich.merge(pd.concat(oof),on='id',validate='one_to_one',how='left')
    assert rich[['bt_logit','bt_support_a','bt_support_b']].notna().all().all()
    rich.to_csv(output/'rich_oof_dataset.csv',index=False,float_format='%.17g')
    warm.to_csv(output/'early_warm_dataset.csv',index=False,float_format='%.17g')
    target_ids=set(pd.read_csv(BASE/'frozen_SAB.csv').id)
    old=pd.read_csv(BASE/'validation_predictions.csv',float_precision='round_trip')
    old_cb=old[(old.regime=='all_tier_history_all_tier_labels')&(old.model=='cb_depth2/raw')].set_index('id')
    old_elo=old[(old.regime=='frozen_SAB')&(old.model=='elo')].set_index('id')
    old_bt=pd.read_csv(BASE.parent/'team_strength/predictions.csv',float_precision='round_trip')
    old_bt=old_bt[(old_bt.regime=='SAB')&(old_bt.model=='bt_C1/smooth')].set_index('id')
    metrics,predictions,domains,stack_history,stack_report=[],[],[],[],[]
    for fold,(start,end) in enumerate(zip(boundaries,boundaries[1:]),1):
        past,va=temporal_split(rich,start,end)
        va=va[va.id.isin(target_ids)].copy()
        ledger.claim(f'bt_outer_{fold}')
        bt=TeamStrengthModel().fit(past,start)
        joblib.dump(bt,output/f'bt_outer_{fold}.joblib')
        va=bt_columns(bt,past,va)
        idx=va.id.to_numpy()
        np.testing.assert_array_equal(old_bt.loc[idx].y,va.y)
        B,C,E=(t.loc[idx].p.to_numpy() for t in (old_bt,old_cb,old_elo))
        forecasts=dict(old_blend=(B+C)/2,old_elo=E)
        for spec in protocol['candidates']:
            sample=past
            val=va
            if spec.get('early_warmup'):
                sample,all_va=temporal_split(warm,start,end)
                val=all_va.set_index('id').loc[idx].reset_index()
            if spec['low_weight']==0:
                sample=sample[sample.tier.isin(['S','A','B'])]
            ledger.claim(f'cb_{fold}_{spec["name"]}')
            model=NativeCatBoost(spec).fit(sample,start)
            p=model.predict(val)
            path=output/f'fold{fold}_{spec["name"]}.joblib'
            joblib.dump(model,path)
            np.testing.assert_array_equal(p,joblib.load(path).predict(val))
            residual=0.
            for bo in (1,3,5,np.nan):
                probe=val.assign(best_of=bo)
                deviation=np.abs(model.predict(probe)+model.predict(swap_rich(probe))-1).max()
                residual=max(residual,float(deviation))
            np.testing.assert_allclose(residual,0,atol=1e-12)
            np.testing.assert_array_equal(p,model.predict(val[val.columns[::-1]]))
            if spec['name']=='control':
                np.testing.assert_allclose(p,C,atol=2e-15,rtol=0)
            domains.append(dict(fold=fold,model=spec['name'],train_rows=len(sample),weight_sum=model.weight_sum_,
                swap_max=residual,reload_exact=True,feature_count=len(model.features_.columns_)))
            forecasts[spec['name']+'/raw']=p
            forecasts[spec['name']+'/smooth']=apply_policy(p,val,'smooth')
            forecasts[spec['name']+'/half_oldBT']=(B+p)/2
        x=np.column_stack([B,C,forecasts['rich_bt_low25/raw']])
        prior=np.array([.5,.5,0.])
        weights,slope=prior,1.
        if stack_history:
            hx=np.vstack([v[0] for v in stack_history]);hy=np.concatenate([v[1] for v in stack_history])
            ledger.claim(f'meta_weights_{fold}')
            weights=convex_weights(hx,hy,prior)
            ledger.claim(f'meta_temperature_{fold}')
            slope=fit_temperature(hy,hx@weights)
        forecasts['past_OOF_stack']=x@weights
        forecasts['past_OOF_stack_calibrated']=temperature(x@weights,slope)
        stack_report.append(dict(fold=fold,past_oof_rows=sum(len(v[1]) for v in stack_history),weights=weights.tolist(),temperature=slope))
        stack_history.append((x,va.y.to_numpy(int)))
        for name,p in forecasts.items():
            metrics.append(dict(fold=fold,model=name,**scalar_metrics(va.y,p)))
            predictions.extend(dict(fold=fold,id=int(i),start=s,y=int(y),best_of=float(bo),model=name,p=float(prob))
                for i,s,y,bo,prob in zip(va.id,va.start,va.y,va.best_of,p))
        pd.DataFrame(metrics).to_csv(output/'fold_metrics.csv',index=False)
        print(f'fold {fold} done: raw primary LL={metrics[-4]["log_loss"]:.6f}; past-OOF LL={metrics[-2]["log_loss"]:.6f}',flush=True)
    predictions=pd.DataFrame(predictions)
    predictions.to_csv(output/'predictions.csv',index=False,float_format='%.17g')
    pooled=[dict(model=name,**scalar_metrics(g.y,g.p)) for name,g in predictions.groupby('model',sort=False)]
    pd.DataFrame(pooled).to_csv(output/'pooled_metrics.csv',index=False)
    pd.DataFrame(domains).to_csv(output/'domain_checks.csv',index=False)
    write(output/'stack.json',stack_report)
    reference=predictions[predictions.model=='old_blend'].set_index('id')
    intervals={}
    for name in ['raw/half_oldBT','rich_bt_low25/half_oldBT','rich_warm25/half_oldBT','past_OOF_stack','past_OOF_stack_calibrated']:
        group=predictions[predictions.model==name].set_index('id').loc[reference.index]
        intervals[name]=paired_block_intervals(group.y,group.p,reference.p,group.start.str[:10],repeats=2000,seed=42)
    write(output/'paired_intervals.json',intervals)
    changed=[name for name,digest in before.items() if sha(name)!=digest]
    if changed:raise AssertionError('Protected input changed: '+str(changed))
    write(output/'completion.json',dict(status='complete',fit_claims=len(list((output/'fit_ledger').glob('*.json'))),
                classifier_or_meta_fit_max=62,old_test_evaluated=False,production_unchanged=True,publishable=False,
                early_series_admitted=len(early),core_and_source_sha256=before))
    print(pd.DataFrame(pooled).sort_values('log_loss').to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    run(parser.parse_args().output)

"""Fixed zero-fit ensembles and descriptive uncertainty on exposed validation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cs2_predictor.experiment_stats import paired_block_intervals
from scripts.run_baseline_research import ROOT, scalar_metrics, sha, write


def fixed_average(matrix,regimes,models,policy):
    columns=[(r,m+'/'+policy) for r in regimes for m in models]
    selected=matrix.loc[:,columns]
    if selected.isna().any().any():
        raise ValueError('Missing ensemble member')
    return selected.mean(axis=1).to_numpy()


def run(source,output):
    source,output=Path(source),Path(output)
    output.mkdir(parents=True,exist_ok=False)
    frame=pd.read_csv(source/'validation_predictions.csv',float_precision='round_trip')
    if frame.duplicated(['id','regime','model']).any():
        raise ValueError('Duplicate forecast key')
    reference=frame[(frame.regime=='frozen_SAB')&(frame.model=='elo')].set_index('id').sort_index()
    for _,group in frame.groupby(['regime','model']):
        aligned=group.set_index('id').loc[reference.index]
        if not np.array_equal(aligned.y,reference.y):
            raise ValueError('Misaligned outcomes')
    matrix=frame.pivot(index='id',columns=['regime','model'],values='p').loc[reference.index]
    names=json.loads((source/'protocol.json').read_text())['candidates']
    candidates=[r['name'] for r in names]
    lr=['lr_minimal','lr_robust_001','lr_robust_01','lr_robust_1','lr_shared_bo','lr_reliability']
    cb=['cb_depth2','cb_depth3','cb_decay90']
    regimes=frame.regime.unique().tolist()
    forecasts={}
    def average(regimes,models,policy):
        return fixed_average(matrix,regimes,models,policy)
    for regime in regimes:
        forecasts[regime+'/mean12_raw']=average([regime],candidates,'raw')
        forecasts[regime+'/mean12_smooth']=average([regime],candidates,'smooth')
        forecasts[regime+'/mean6_lr_raw']=average([regime],lr,'raw')
        forecasts[regime+'/mean3_cb_raw']=average([regime],cb,'raw')
    forecasts['cross_regime_mean36_smooth']=average(regimes,candidates,'smooth')
    forecasts['cross_regime_mean9_cb_raw']=average(regimes,cb,'raw')
    forecasts['cross_regime_median36_raw']=matrix.loc[:,[(r,m+'/raw') for r in regimes for m in candidates]].median(axis=1).to_numpy()
    forecasts['half_frozen_elo_half_mean36_raw']=.5*reference.p.to_numpy()+.5*average(regimes,candidates,'raw')
    scores,intervals=[],{}
    for name,p in forecasts.items():
        scores.append(dict(model=name,**scalar_metrics(reference.y,p)))
        intervals[name]=paired_block_intervals(reference.y,p,reference.p,reference.start.str[:10],repeats=2000,seed=42)
    scores=pd.DataFrame(scores)
    scores.to_csv(output/'ensemble_metrics.csv',index=False)
    write(output/'ensemble_intervals.json',intervals)
    export=reference[['fold','start','y','best_of','history_count']].copy()
    for name,p in forecasts.items():
        export[name]=p
    export.to_csv(output/'ensemble_predictions.csv',float_format='%.17g')
    # Cross-regime data effect, and the best single model chosen only after scoring.
    pooled=pd.read_csv(source/'pooled_metrics.csv')
    comparisons={}
    for regime in regimes:
        best=pooled[pooled.regime==regime].sort_values('log_loss').iloc[0]['model']
        for model in dict.fromkeys(['elo',best]):
            p=matrix[(regime,model)].to_numpy()
            comparisons[regime+'/'+model]=paired_block_intervals(reference.y,p,reference.p,reference.start.str[:10],repeats=2000,seed=42)
    write(output/'data_and_postselected_single_intervals.json',comparisons)
    fold_scores=[]
    for name,p in forecasts.items():
        for fold in reference.fold.unique():
            mask=reference.fold.to_numpy()==fold
            fold_scores.append(dict(model=name,fold=int(fold),**scalar_metrics(reference.y.to_numpy()[mask],p[mask])))
    pd.DataFrame(fold_scores).to_csv(output/'ensemble_fold_metrics.csv',index=False)
    coverage=[]
    for regime in regimes:
        rows=frame[(frame.regime==regime)&(frame.model=='elo')]
        coverage.append(dict(regime=regime,n=len(rows),history_below5=int((rows.history_count<5).sum()),
                             history_below20=int((rows.history_count<20).sum()),median_history=float(rows.history_count.median())))
    pd.DataFrame(coverage).to_csv(output/'history_coverage.csv',index=False)
    write(output/'manifest.json',dict(source_predictions_sha256=sha(source/'validation_predictions.csv'),
         main_protocol_sha256=sha(source/'protocol.json'),ensemble_protocol_sha256=sha(ROOT/'reports/baseline_research_20261117_v1/ensemble_protocol.json'),
         new_fits=0,publishable=False,uncertainty='unadjusted descriptive intervals on exposed development windows; post-selection optimism'))
    # Standalone exported figure; model and dataset code remain frozen.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    selected=pooled[pooled.model.isin(['elo','nested_selected','nested_selected_half','nested_selected_temperature'])]
    for i,regime in enumerate(regimes):
        part=selected[selected.regime==regime]
        axes[0].plot(np.arange(len(part)),part.log_loss,marker='o',label=['SAB','All history','All history + labels'][i])
    axes[0].set_xticks(range(4),['Elo','Inner winner','Winner half','Winner temperature'],rotation=15)
    axes[0].set_ylabel('Log loss (lower is better)')
    axes[0].set_title('Locked nested procedure: same 466 targets')
    axes[0].axhline(np.log(2),color='gray',linestyle=':',label='50/50')
    axes[0].legend(fontsize=8)
    cross=scores[scores.model.str.startswith('cross_')|scores.model.str.startswith('half_frozen')]
    axes[1].barh(range(len(cross)),cross.log_loss,color='#367ca6')
    axes[1].set_yticks(range(len(cross)),['Mean36 smooth','Mean9 CatBoost','Median36 raw','Half Elo + mean36'])
    axes[1].axvline(float(pooled[(pooled.regime=='frozen_SAB')&(pooled.model=='elo')].log_loss.iloc[0]),color='#d55e00',label='Frozen SAB Elo')
    axes[1].set_xlim(.67,.70)
    axes[1].set_xlabel('Log loss (lower is better)')
    axes[1].set_title('Fixed zero-fit ensembles (exploratory)')
    axes[1].legend(fontsize=8)
    fig.suptitle('Exposed development evaluation; no independent superiority established',fontsize=11)
    fig.savefig(output/'comparison.png',dpi=160)
    plt.close(fig)
    print(scores.sort_values('log_loss').to_string(index=False))
    print(pd.DataFrame(coverage).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    run(args.source,args.output)

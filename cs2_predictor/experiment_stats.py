"""Fixed descriptive metrics and paired date-block bootstrap; no selection."""
import numpy as np
from .modeling import metrics


def score_summary(y,p):
    y,p=np.asarray(y),np.asarray(p,dtype=float)
    result=metrics(y,p)
    bins=np.minimum((p*10).astype(int),9)
    calibration=[]
    for i in range(10):
        mask=bins==i
        calibration.append(dict(bin=i,n=int(mask.sum()),predicted=float(p[mask].mean()) if mask.any() else None,
                                observed=float(y[mask].mean()) if mask.any() else None))
    result['calibration']=calibration
    result['ece']=sum(b['n']/len(y)*abs(b['predicted']-b['observed']) for b in calibration if b['n'])
    return result


def paired_block_intervals(y,candidate,reference,groups,repeats=2000,seed=42):
    y=np.asarray(y,dtype=int)
    candidate,reference=np.asarray(candidate,dtype=float),np.asarray(reference,dtype=float)
    groups=np.asarray(groups)
    if not (len(y)==len(candidate)==len(reference)==len(groups)) or not len(y):
        raise ValueError('Paired data must have matching nonempty lengths')
    score_summary(y,candidate)
    score_summary(y,reference)
    def losses(p):
        clipped=np.clip(p,.001,.999)
        return dict(log_loss=-(y*np.log(clipped)+(1-y)*np.log(1-clipped)),brier=(p-y)**2,
                    accuracy=((p>=.5)==y).astype(float))
    left,right=losses(candidate),losses(reference)
    differences={k:left[k]-right[k] for k in left}
    unique=np.unique(groups)
    result=dict(status='ok' if len(unique)>=5 else 'insufficient_clusters',clusters=len(unique),
                method='paired UTC-start-date block percentile bootstrap',repeats=repeats,seed=seed,
                direction='candidate minus reference; lower LL/Brier is better',metrics={})
    for k,v in differences.items():
        result['metrics'][k]=dict(point=float(v.mean()),low=None,high=None)
    if len(unique)<5:
        return result
    # Whole dates are sampled together; different models use identical draws.
    indices=[np.flatnonzero(groups==g) for g in unique]
    rng=np.random.default_rng(seed)
    samples={k:[] for k in differences}
    for _ in range(repeats):
        selected=np.concatenate([indices[i] for i in rng.integers(0,len(unique),len(unique))])
        for k,v in differences.items():
            samples[k].append(float(v[selected].mean()))
    for k,values in samples.items():
        low,high=np.quantile(values,[.025,.975])
        result['metrics'][k].update(low=float(low),high=float(high))
    return result

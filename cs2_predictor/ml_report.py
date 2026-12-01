"""Versioned ML comparison reports on identical IDs, never model selection."""
import numpy as np
import pandas as pd
from .modeling import metrics


def comparison_report(frame,predictions,metadata):
    if frame.empty or frame.id.duplicated().any() or 'original' not in predictions:
        raise ValueError('Nonempty unique match IDs and original reference required')
    result=dict(metadata=metadata,n=len(frame),match_ids=frame.id.astype(int).tolist(),metrics={},
                missing_values={c:int(frame[c].isna().sum()) for c in frame},delta_vs_original={},degradations={})
    y=frame.y.to_numpy()
    for name,series in predictions.items():
        if not isinstance(series,pd.Series) or series.index.duplicated().any() or set(series.index)!=set(frame.id):
            raise ValueError('All predictions must have identical match IDs')
        p=series.reindex(frame.id).to_numpy(dtype=float)
        score=metrics(y,p)
        indices=np.minimum((p*10).astype(int),9)
        bins=[]
        for i in range(10):
            mask=indices==i
            bins.append(dict(bin=i,lower=i/10,upper=(i+1)/10,n=int(mask.sum()),
                             predicted=float(p[mask].mean()) if mask.any() else None,
                             observed=float(y[mask].mean()) if mask.any() else None))
        score['calibration']=bins
        score['ece']=sum(b['n']/len(p)*abs(b['predicted']-b['observed']) for b in bins if b['n'])
        result['metrics'][name]=score
    base=result['metrics']['original']
    for name,score in result['metrics'].items():
        result['delta_vs_original'][name]={k:score[k]-base[k] for k in ('log_loss','brier','accuracy','ece')}
        result['degradations'][name]=[k for k in ('log_loss','brier','ece') if score[k]>base[k]+1e-12]
        if score['accuracy']<base['accuracy']-1e-12:
            result['degradations'][name].append('accuracy')
    return result

"""Offline descriptive comparison on systematically sampled, previously exposed fixtures."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.live_map_score import map_probability

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def pair(markets, market_id, cutoff):
    market = markets.get(str(market_id), {}).get('outcomes', {})
    sides = []
    for oid in (market_id, market_id + 1):
        events = market.get(str(oid), {}).get('players', {}).get('0', [])
        prior = [(pd.Timestamp(x['createdAt']), x) for x in events if pd.Timestamp(x['createdAt']) <= cutoff]
        if not prior:
            return None
        last = max(t for t, _ in prior)
        values = {(x['active'], x['price']) for t, x in prior if t == last}
        if len(values) != 1:
            return None
        active, price = values.pop()
        if active is not True or price is None or not np.isfinite(price) or price <= 1:
            return None
        sides.append((last, price))
    (ta, ka), (tb, kb) = sides
    return dict(odds1=ka, odds2=kb, changed1=ta.isoformat(), changed2=tb.isoformat(),
                age_minutes=(cutoff-min(ta,tb)).total_seconds()/60, p=kb/(ka+kb))


def main():
    r = ROOT/'reports'
    predictions = pd.read_csv(r/'player_vrs_corrected_20261117_v1/run/predictions.csv')
    series = predictions.query("cohort=='market' and model=='vrs_scale_half_old'").set_index('id')
    maps = pd.read_csv(r/'vrs_residual_maps_20261117_v1/run/map_predictions.csv').query("model=='half_vrs_half_map_cb' and fold==3").set_index('id')
    actual = pd.DataFrame(json.loads((r/'map_result_v1/unified/bundle.json').read_text(encoding='utf-8'))['records']).set_index('id')
    checkpoints = pd.read_csv(r/'live_map_score_20261118_v1/checkpoints.csv')
    rows, skipped = [], []
    targets = json.loads((OUT/'targets.json').read_text(encoding='utf-8'))
    for t in targets:
        path = OUT/('historical-odds_'+t.get('fixture','')+'.json.gz')
        reason = 'fixture unmatched' if 'fixture' not in t else 'archive unavailable'
        if not path.exists():
            skipped.append((t['id'], reason))
            continue
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            history = json.load(f)
        assert history['fixtureId'] == t['fixture']
        markets = history['bookmakers'].get('pinnacle', {}).get('markets', {})
        cutoff = pd.Timestamp(t['cut'])
        if cutoff >= min(pd.Timestamp(t['start']), pd.Timestamp(t['provider_start'])):
            skipped.append((t['id'], 'cutoff at or after scheduled start'))
            continue
        if t['cohort'] == 'series':
            rec = series.loc[int(t['id'])]
            assert cutoff == pd.Timestamp(rec.start)
            units = [(t['id'], 171, rec, t['a'])]
        else:
            units = [(mid, 1747 + 2*(int(actual.loc[mid,'map_index'])-1), rec, actual.loc[mid,'team_a_name'])
                     for mid, rec in maps[maps.series_id.eq(t['id'])].iterrows() if mid in set(checkpoints.map_id)]
        for mid, market_id, rec, a in units:
            quote = pair(markets, market_id, cutoff)
            if quote is None:
                skipped.append((mid,'no active pair'))
                continue
            assert a in (t['a'],t['b'])
            reverse = bool(t['reverse']) != (a != t['a'])
            book = 1-quote['p'] if reverse else quote['p']
            model = rec.p
            base = dict(target=t['id'], id=mid, fixture=t['fixture'], cutoff=t['cut'], market_id=market_id,
                        source_first=t['first'], source_second=t['second'], team_a=a, y=int(rec.y), reverse=reverse,
                        **{k:v for k,v in quote.items() if k!='p'})
            rows.append(dict(base, unit=t['cohort'], model=model, book=book, half=(model+book)/2))
            if t['cohort']=='maps':
                for pt in checkpoints[checkpoints.map_id.eq(mid)].itertuples():
                    assert rec.y==pt.y
                    rows.append(dict(base,unit='round_'+str(pt.round), model=map_probability(pt.a,pt.b,model,.5),
                                     book=map_probability(pt.a,pt.b,book,.5),
                                     half=map_probability(pt.a,pt.b,(book+model)/2,.5)))
    data = pd.DataFrame(rows)
    data.to_csv(OUT/'paired.csv',index=False)
    summaries=[]
    for unit, g in data.groupby('unit'):
        losses = -np.log(np.where(g.y.to_numpy()[:,None],g[['model','book','half']],1-g[['model','book','half']]))
        clusters = g.target.unique()
        row = dict(unit=unit, n=len(g), series=len(clusters),fresh_15m=int((g.age_minutes<=15).sum()),
                   **dict(zip(['model','book','half'],losses.mean(axis=0))))
        if len(clusters)>1:
            rng=np.random.default_rng(42)
            blocks=[np.where(g.target==k)[0] for k in clusters]
            delta = losses[:,2]-losses[:,0]
            diffs=[delta[np.concatenate([blocks[i] for i in draw])].mean() for draw in rng.integers(0,len(blocks),(2000,len(blocks)))]
            row['half_minus_model_interval']=np.quantile(diffs,[.025,.975]).tolist()
        summaries.append(row)
    (OUT/'results.json').write_text(json.dumps(dict(metrics=summaries,exclusions=skipped),indent=2),encoding='utf-8')
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__=='__main__':
    main()

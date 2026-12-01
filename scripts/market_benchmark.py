"""Pure market snapshot alignment and paired evaluation, no network or fitting."""
from collections import defaultdict
import math
import pandas as pd


def select_market_pair(rows,match_id,team_a_id,team_b_id,asof):
    cutoff=pd.Timestamp(asof)
    if cutoff.tzinfo is None or team_a_id==team_b_id:raise ValueError('Require aware cutoff and two teams')
    groups=defaultdict(list)
    for row in rows:
        if (row.get('match_id')!=match_id or row.get('source')!='eo_market'
            or row.get('market_type')!='match_winner' or row.get('map_number') is not None
            or row.get('in_play') is not False or row.get('book_count',0)<2):continue
        at=pd.Timestamp(row['captured_at'])
        if at.tzinfo is None:raise ValueError('Quote timestamp must be aware')
        if at>cutoff:continue
        groups[(at,row['market_id'])].append(row)
    eligible=[]
    for (at,market),items in groups.items():
        if len(items)!=2 or {r.get('participant_id') for r in items}!={team_a_id,team_b_id}:continue
        prices={r['participant_id']:float(r['price']) for r in items}
        if any(not math.isfinite(v) or v<=1 for v in prices.values()):raise ValueError('Invalid decimal price')
        total=sum(1/v for v in prices.values())
        if not math.isclose(total,1.,rel_tol=0,abs_tol=1e-6):raise ValueError('Provider fair probabilities do not sum to one')
        inputs=[pd.Timestamp(r['input_oldest_at']) for r in items if r.get('input_oldest_at')]
        if any(t.tzinfo is None or t>at for t in inputs):raise ValueError('Invalid input timestamp')
        eligible.append(dict(p_market=1/prices[team_a_id],captured_at=at.isoformat(),market_id=market,
            input_oldest_at=min(inputs).isoformat() if inputs else None,
            capture_age_minutes=(cutoff-at).total_seconds()/60,
            probability_method='provider_fair_reciprocal',book_count=min(r['book_count'] for r in items)))
    if not eligible:return None
    eligible.sort(key=lambda r:pd.Timestamp(r['captured_at']),reverse=True)
    if len(eligible)>1 and eligible[0]['captured_at']==eligible[1]['captured_at']:raise ValueError('Ambiguous market snapshot')
    return eligible[0]

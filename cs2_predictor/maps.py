"""Pre-series conditional map baseline, isolated from production series models."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from math import exp, isfinite
import re
import unicodedata

SCHEMA = 'premap-v1-strict-availability'
SCHEMAS = {'strict': SCHEMA, 'historical-backtest': 'premap-v1-historical-backtest'}


def instant(value):
    d = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if d.tzinfo is None:
        raise ValueError('Explicit timezone required')
    return d.astimezone(timezone.utc)


def name_key(value):
    return ''.join(c for c in unicodedata.normalize('NFKC', value).casefold() if c.isalnum())


def event_key(value):
    # Only observed variants; no blanket stripping of years, seasons or stages.
    aliases = {
        'ESL Pro League Season 24 2026': 'ESL Pro League Season 24',
        'FISSURE PLAYGROUND Season 3 2026': 'FISSURE Playground 3',
        'BLAST Open Porto Fall 2026': 'BLAST Open Porto 2026',
        'BLAST Bounty 2026 Season 2': 'BLAST Bounty Summer 2026',
        'BLAST Bounty 2026 Season 2 Finals': 'BLAST Bounty Summer 2026',
    }
    return name_key({name_key(k): v for k, v in aliases.items()}.get(name_key(value), value))


def event_context(record):
    event, stage = record['event'], record.get('stage', '')
    m = re.search(r'\s+Stage\s+([123])$', event, re.I)
    if m:
        stage, event = 'Stage '+m[1], event[:m.start()]
    if 'blast bounty' in event.casefold():
        if 'finals' in event.casefold():
            stage = 'Playoffs'
        elif 'season 2' in event.casefold():
            stage = 'Qualifier'
    return event_key(event), name_key(stage)


def join_series(rlin, panda):
    rows = []
    for a in rlin:
        hits = []
        for b in panda:
            if sorted(map(name_key, a['teams'])) != sorted(map(name_key, b['teams'])):
                continue
            ae, ast = event_context(a); be, bst = event_context(b)
            # Stage constraints are binding for explicitly staged catalogs.
            staged = bool(re.fullmatch(r'stage[123]',ast) or re.fullmatch(r'stage[123]',bst) or 'blastbounty' in ae)
            if ae != be or (staged and ast != bst and not (ast == 'stage3' and bst == 'playoffs')):
                continue
            if abs((instant(a['start'])-instant(b['start'])).total_seconds()) <= 10800:
                hits.append(b['id'])
        rows.append(dict(rlin_id=a['id'], pandascore_id=hits[0] if len(hits)==1 else None,
                         candidates=sorted(hits), status='matched' if len(hits)==1 else 'ambiguous' if hits else 'unmatched',
                         method='unordered_names+observed_event_aliases+stage+UTC_3h', source=a))
    counts = Counter(r['pandascore_id'] for r in rows if r['pandascore_id'])
    for r in rows:
        if r['pandascore_id'] and counts[r['pandascore_id']] > 1:
            r.update(status='ambiguous', pandascore_id=None, reason='reverse_nonunique')
    return rows


def history_features(target, history):
    cutoff = instant(target['start'])
    eligible = [h for h in history if h['series_id'] != target['series_id']
                and h.get('ended_at') and h.get('available_at')
                and instant(h['ended_at']) < cutoff and instant(h['available_at']) < cutoff]
    eligible.sort(key=lambda h: (h['ended_at'], h['id']))
    ratings, team_rows = defaultdict(lambda: 1500.), defaultdict(list)
    for h in eligible:
        a,b=h['team_a'],h['team_b']
        expected=1/(1+10**((ratings[b]-ratings[a])/400))
        delta=20*(h['team_a_win']-expected)
        ratings[a]+=delta;ratings[b]-=delta
        for team,win in ((a,h['team_a_win']),(b,1-h['team_a_win'])):
            team_rows[team].append((h,win))
    def stats(team):
        rows=team_rows[team]
        maps=[(h,w) for h,w in rows if h.get('map_name')==target['map_name']]
        # Smoothed general win rate provides an explicit map-history fallback.
        general=(sum(w for _,w in rows[-10:])+1)/(len(rows[-10:])+2)
        result=dict(elo=ratings[team],history=len(rows),map_count=len(maps),form=general,
                    map_wr=(sum(w for _,w in maps)+4*general)/(len(maps)+4),
                    rest=(cutoff-instant(rows[-1][0]['ended_at'])).total_seconds()/86400 if rows else None)
        for days in (30,90,180):
            window=[w for h,w in maps if (cutoff-instant(h['ended_at'])).total_seconds()<=days*86400]
            result['wr'+str(days)]=(sum(window)+4*general)/(len(window)+4)
            result['n'+str(days)]=len(window)
        return result
    a,b=stats(target['team_a']),stats(target['team_b'])
    f={key+'_diff':a[key]-b[key] if a[key] is not None and b[key] is not None else None
       for key in ('elo','form','map_wr','history','map_count','rest','wr30','wr90','wr180')}
    f.update(history_a=a['history'],history_b=b['history'],map_count_a=a['map_count'],map_count_b=b['map_count'],
             **{f'n{days}_{side}':v['n'+str(days)] for days in (30,90,180) for side,v in (('a',a),('b',b))})
    return f


def combined_features(target, history):
    """PandaScore strength uses the existing FeatureState; maps/events stay separate."""
    from types import SimpleNamespace
    from .features import FeatureState
    cutoff=instant(target['start'])
    prior=[h for h in history if h['series_id']!=target['series_id'] and h.get('ended_at') and h.get('available_at')
           and instant(h['ended_at'])<cutoff and instant(h['available_at'])<cutoff]
    maps=[h for h in prior if h.get('source_kind')=='rlin_map']
    f=history_features(target,maps)
    state=FeatureState()
    for h in sorted((h for h in prior if h.get('source_kind')=='pandascore'),key=lambda h:(h['ended_at'],h['id'])):
        state.update(SimpleNamespace(team_a=h['team_a'],team_b=h['team_b'],winner=h['team_a'] if h['team_a_win'] else h['team_b'],end=h['ended_at']))
    values,_=state.features(SimpleNamespace(team_a=target['team_a'],team_b=target['team_b'],start=target['start'],best_of=target.get('best_of')))
    f['elo_diff']=float(values['elo_diff'])
    for key in ('wr5','wr10','wr20','count30','rest','h2h','opp_strength'):
        a,b=values[key+'_a'],values[key+'_b']
        f['panda_'+key+'_diff']=float(a-b) if isfinite(a) and isfinite(b) else None
    for side in ('a','b'):f['panda_history_'+side]=len(state.history[target['team_'+side]])
    f['panda_history_diff']=f['panda_history_a']-f['panda_history_b']
    aggregate_names=('round_share','ct_win','t_win','fullbuy_win','adr','opening','trade')
    for metric in aggregate_names:
        values=[]
        for team in (target['team_a'],target['team_b']):
            observations=[h.get('aggregates',{}).get(team,{}).get(metric,{}) for h in maps]
            observations=[x for x in observations if x.get('n',0)>0 and x.get('value') is not None and isfinite(x['value'])]
            n=sum(x['n'] for x in observations)
            values.append(sum(x['value']*x['n'] for x in observations)/n if n else None)
        f[metric+'_diff']=values[0]-values[1] if None not in values else None
        f[metric+'_coverage_diff']=sum(bool(h.get('aggregates',{}).get(target['team_a'],{}).get(metric,{}).get('n')) for h in maps)-sum(bool(h.get('aggregates',{}).get(target['team_b'],{}).get(metric,{}).get('n')) for h in maps)
    return f


def map_specialization_features(target,history,prior_count=10,half_life_days=60):
    """As-of map Elo, opponent-adjusted residuals and decayed map form.

    Defaults are experiment constants, not estimated on a held-out period.
    """
    cutoff=instant(target['start'])
    prior=[h for h in history if h.get('source_kind')=='rlin_map' and h['series_id']!=target['series_id']
           and h.get('ended_at') and h.get('available_at')
           and instant(h['ended_at'])<cutoff and instant(h['available_at'])<cutoff]
    prior.sort(key=lambda h:(instant(h['available_at']),instant(h['ended_at']),h['id']))
    ratings=defaultdict(lambda:1500.);observations=defaultdict(list);overall=defaultdict(list)
    for h in prior:
        a,b=h['team_a'],h['team_b'];y=h['team_a_win']
        overall[a].append(y);overall[b].append(1-y)
        if h['map_name']!=target['map_name']:continue
        ra,rb=ratings[a],ratings[b];p=1/(1+10**((rb-ra)/400));delta=20*(y-p)
        weight=2**(-max(0,(cutoff-instant(h['start'])).total_seconds()/86400)/half_life_days)
        observations[a].append((y,rb,y-p,weight));observations[b].append((1-y,ra,p-y,weight))
        ratings[a]+=delta;ratings[b]-=delta
    def stats(team):
        obs=observations[team];n=len(obs);effective=sum(x[3] for x in obs)
        general=(sum(overall[team])+1)/(len(overall[team])+2)
        return dict(smooth=(sum(x[0] for x in obs)+prior_count*general)/(n+prior_count),elo=ratings[team],
                    opponent_elo=sum(x[1] for x in obs)/n if n else 1500.,
                    residual=sum(x[2] for x in obs)/(n+prior_count),
                    decay_wr=(sum(x[0]*x[3] for x in obs)+prior_count*general)/(effective+prior_count),
                    decay_residual=sum(x[2]*x[3] for x in obs)/(effective+prior_count),effective_n=effective)
    a,b=stats(target['team_a']),stats(target['team_b'])
    result={'map_'+key+'_diff':a[key]-b[key] for key in a}
    result.update(map_observations_a=len(observations[target['team_a']]),map_observations_b=len(observations[target['team_b']]),
                  map_effective_n_a=a['effective_n'],map_effective_n_b=b['effective_n'])
    return result


def make_dataset(records, history, availability_mode='strict', combined=False):
    if availability_mode not in SCHEMAS:
        raise ValueError('Unknown availability mode')
    if any(r.get('availability_mode',availability_mode)!=availability_mode for r in [*records,*history]):
        raise ValueError('Cannot mix availability modes')
    if len({r['id'] for r in records}) != len(records):
        raise ValueError('Duplicate map ID')
    return [{**r, 'features': (combined_features if combined else history_features)(r, history),
             'schema': SCHEMAS[availability_mode]+('-combined-v1' if combined else '')}
            for r in sorted(records, key=lambda r:(r['start'],r['series_id'],r['id']))]


def temporal_split(rows):
    # Entire simultaneous start-time cohorts stay together, as do series.
    groups=defaultdict(list)
    for r in rows:groups[r['series_id']].append(r)
    for rs in groups.values():
        if len({r['start'] for r in rs})!=1:
            raise ValueError('Series must share pre-series cutoff')
    times=sorted({r['start'] for r in rows})
    if len(times)<3:
        return dict(train=list(rows),validation=[],test=[])
    vb,tb=times[max(1,int(len(times)*.6))],times[min(len(times)-1,max(2,int(len(times)*.8)))]
    return dict(train=[r for r in rows if r['start']<vb],
                validation=[r for r in rows if vb<=r['start']<tb],test=[r for r in rows if r['start']>=tb])


class MapBaseline:
    """Fixed rating control; no fitted weights and no claims of calibration."""
    schema=SCHEMA

    def predict(self, features):
        d=features.get('elo_diff',0.)
        if d is None or not isfinite(d):
            raise ValueError('Invalid rating')
        # Map-specialization offset; symmetric under swapping teams.
        logit=d/400*2.302585093+2*features.get('map_wr_diff',0.)
        return 1/(1+exp(-max(-30,min(30,logit))))


def series_probability(probabilities):
    n=len(probabilities)
    if n not in (1,3,5) or any(not isfinite(p) or not 0<=p<=1 for p in probabilities):
        raise ValueError('Require BO1/3/5 probabilities in [0,1]')
    wins=[1.]+[0.]*n
    for p in probabilities:
        new=[0.]*(n+1)
        for k,v in enumerate(wins):
            new[k]+=v*(1-p)
            if k<n:new[k+1]+=v*p
        wins=new
    return sum(wins[n//2+1:])

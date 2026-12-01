"""Isolated event-features-v1. Pure calculations over reviewed canonical maps.

Canonical identities must be supplied by a reviewed crosswalk, never inferred
from clan names. Missing optional groups disable the entire group's features.
No training, network, SQLite writes, veto inputs or baseline integration.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import re

VERSION = 'event-features-v1'


def instant(value):
    if not isinstance(value, str):
        raise ValueError('Timezone-aware timestamp required')
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if result.tzinfo is None:
        raise ValueError('Timezone-aware timestamp required')
    return result.astimezone(timezone.utc)


def stable_players(teams):
    ids = [p for roster in teams.values() for p in roster]
    return (len(teams) == 2 and all(len(v) == 5 for v in teams.values()) and len(set(ids)) == 10
            and all(isinstance(p, str) and re.fullmatch(r'765\d{14}', p) for p in ids))


def match_candidates(observed, candidates):
    """Evidence score is diagnostic. Verification requires ALL checks and uniqueness.

    trusted authority denotes a human-reviewed external stable-ID crosswalk;
    this function cannot establish the truth of user-supplied evidence itself.
    """
    evidence = []
    for candidate in candidates:
        checks = {key: bool(observed.get(key)) and observed.get(key) == candidate.get(key)
                  for key in ('tournament_id', 'map_name', 'map_number', 'score', 'winner', 'teams')}
        try:
            checks['time'] = abs((instant(observed['start'])-instant(candidate['start'])).total_seconds()) <= 3600
        except (ValueError, KeyError, TypeError):
            checks['time'] = False
        auth = candidate.get('authority', {})
        checks['authority'] = auth.get('trusted') is True and bool(auth.get('reference')) and bool(auth.get('reviewer'))
        checks['stable_rosters'] = stable_players(candidate.get('teams', {}))
        checks['pandascore_ids'] = str(candidate.get('match_id','')).startswith('pandascore:') and str(candidate.get('map_id','')).startswith('pandascore:game:')
        evidence.append(dict(map_id=candidate.get('map_id'), checks=checks, confidence=sum(bool(x) for x in checks.values())/len(checks)))
    eligible = [e for e in evidence if all(e['checks'].values())]
    return dict(status='verified' if len(eligible)==1 else 'needs_review',
                map_id=eligible[0]['map_id'] if len(eligible)==1 else None, evidence=evidence)


@dataclass(frozen=True)
class EconomyConfig:
    # Team total freeze-end equipment, not money spent. Exploratory definitions.
    full_buy: int = 20000
    eco_max: int = 7500
    equal_tolerance: int = 2500
    advantage: int = 5000
    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    trade_seconds: float = 5.0

    def __post_init__(self):
        if not 0 <= self.eco_max < self.full_buy or min(self.equal_tolerance,self.advantage) < 0:
            raise ValueError('Invalid equipment thresholds')
        if min(self.prior_alpha,self.prior_beta,self.trade_seconds) <= 0:
            raise ValueError('Positive priors and trade window required')


def quality_control(card):
    errors = []
    rounds, teams = card.get('rounds', []), card.get('teams', {})
    if not card.get('download_verified'): errors.append('download')
    if card.get('technical_status') != 'success': errors.append('parsing')
    if not card.get('mapping_verified'): errors.append('mapping')
    authority=card.get('authority',{})
    if not (authority.get('trusted') is True and authority.get('reference') and authority.get('reviewer')):
        errors.append('mapping_authority')
    if not stable_players(teams): errors.append('steamids')
    if not rounds or [r.get('round_num') for r in rounds] != list(range(1,len(rounds)+1)):
        errors.append('round_sequence')
    counts = Counter(r.get('winner') for r in rounds)
    score = card.get('score', {})
    if (set(score)!=set(teams) or dict(counts)!= {k:v for k,v in score.items() if v}
            or any(type(v) is not int or v<0 for v in score.values()) or len(set(score.values()))<2):
        errors.append('score')
    # MR12 regulation, MR3 overtime; no guessing through truncated demos/restarts.
    if len(score)==2:
        high,low=sorted(score.values(),reverse=True)
        valid = (high==13 and low<=11) or (high>=16 and (high-16)%3==0 and high-4<=low<=high-2)
        if not valid or card.get('winner') != max(score,key=score.get): errors.append('terminal_score')
        running=Counter()
        for r in rounds[:-1]:
            running[r.get('winner')]+=1
            a,b=sorted((running[t] for t in teams),reverse=True)
            if (a==13 and b<=11) or (a>=16 and (a-16)%3==0 and a-4<=b<=a-2):
                errors.append('early_terminal')
    previous_end = -1
    first_ct = rounds[0].get('ct') if rounds else None
    for i,r in enumerate(rounds):
        if set((r.get('ct'),r.get('t'))) != set(teams) or r.get('winner') not in teams:
            errors.append('sides')
        # Sides alternate at 12,24 then every three rounds in OT.
        phase = i//12 if i<24 else 2+(i-24)//3
        if (r.get('ct') == first_ct) != (phase%2==0): errors.append('side_sequence')
        try:
            if not previous_end < r['start_tick'] <= r['freeze_end_tick'] < r['end_tick']: errors.append('ticks')
            previous_end = r['end_tick']
        except (KeyError, TypeError): errors.append('ticks')
        if r.get('participants') != teams: errors.append('participants')
    complete = card.get('completeness', {})
    if complete.get('kills') is not True: errors.append('kills_incomplete')
    ids={p for roster in teams.values() for p in roster}
    bounds={r.get('round_num'):r for r in rounds}
    for table in ('kills','damages'):
        events=card.get(table,[])
        keys=[json.dumps(e,sort_keys=True) for e in events]
        if len(keys)!=len(set(keys)): errors.append('duplicate_'+table)
        for e in events:
            r=bounds.get(e.get('round_num'))
            if not r or not isinstance(e.get('tick'),(int,float)) or not r['freeze_end_tick']<=e['tick']<=r['end_tick']:
                errors.append('event_ticks')
            if e.get('attacker') not in ids or e.get('victim') not in ids: errors.append('event_identity')
        if table=='kills':
            deaths=[(e.get('round_num'),e.get('victim')) for e in events]
            if len(set(deaths))!=len(deaths): errors.append('duplicate_death')
    economy=complete.get('economy') is True and bool(rounds)
    for r in rounds:
        values=r.get('equipment',{})
        economy &= set(values)==set(teams) and all(isinstance(v,(int,float)) and math.isfinite(v) and v>=0 for v in values.values())
    damage=complete.get('damages') is True and all(isinstance(e.get('damage'),(int,float)) and math.isfinite(e['damage']) and 0<=e['damage']<=100 for e in card.get('damages',[]))
    for key in ('source_id','demo_hash','parser_version','patch','map_name','map_id','match_id'):
        if not card.get(key): errors.append('provenance_'+key)
    if not re.fullmatch('[0-9a-f]{64}',card.get('demo_hash','')): errors.append('hash')
    try:
        if instant(card['start'])>=instant(card['end']): errors.append('map_time')
        if card.get('available_at') and instant(card['available_at'])<instant(card['end']): errors.append('availability_time')
    except (KeyError,ValueError,TypeError): errors.append('map_time')
    return dict(download_successful=bool(card.get('download_verified')),parsing_successful=card.get('technical_status')=='success',
                events_complete=not any(e in errors for e in ('round_sequence','ticks','kills_incomplete','event_ticks','duplicate_kills','duplicate_death')),
                match_mapping_verified=bool(card.get('mapping_verified')),qc_passed=not errors,
                ml_ready=not errors and bool(card.get('available_at')),
                groups=dict(economy=bool(economy),damage=damage,opening=complete.get('kills') is True,
                            players=not errors,retake=False,clutch=False,kast=False),errors=sorted(set(errors)))


def measure(values, config, rate=True, sample_size=None):
    n=len(values)
    return dict(value=((sum(values)+config.prior_alpha)/(n+config.prior_alpha+config.prior_beta) if rate else sum(values)/n) if n else None,
                n=n, successes=sum(values) if rate else None, total=sum(values),
                sample_size=n if sample_size is None else sample_size,
                missing_fraction=0.0 if n else 1.0, version=VERSION)


def map_features(card, config=EconomyConfig()):
    qc=quality_control(card)
    if not qc['qc_passed']: raise ValueError('QC refused: '+','.join(qc['errors']))
    return _calculate_map_features(card,qc,config)


def _calculate_map_features(card,qc,config):
    """Shared formulas. Admission stays in map_features; source diagnostics are
    explicitly ineligible for training and never enter aggregate_history.
    """
    rounds=card['rounds']; teams=card['teams']; owner={p:t for t,ps in teams.items() for p in ps}
    team_values={t:{name:[] for name in ('map_win','round_win','ct_win','t_win','full_buy','equal_buy','force_buy','eco','anti_eco','pistol','pistol_conversion','advantage','disadvantage','equipment_diff','round_diff','opening','opening_ct','opening_t','five_v_four','full_buy_ct','full_buy_t')} for t in teams}
    player_values={p:{name:[] for name in ('adr','kd','opening','utility_damage','flash_assists')} for p in owner}
    pairs={a+'>'+b:{'trade':[],'co_round_win':[]} for a in owner for b in owner if a!=b and owner[a]==owner[b]}
    kills=sorted(card.get('kills',[]),key=lambda e:(e['round_num'],e['tick'],e['attacker'],e['victim']))
    rate=card.get('tick_rate',64)
    for t in teams:
        team_values[t]['map_win']=[int(card['winner']==t)]
        team_values[t]['round_diff']=[card['score'][t]-card['score'][next(x for x in teams if x!=t)]]
    for i,r in enumerate(rounds):
        rk=[k for k in kills if k['round_num']==r['round_num']]
        # Simultaneous first kills are ambiguous, not an arbitrarily ordered opening.
        opening=rk[0] if rk and (len(rk)==1 or rk[1]['tick']!=rk[0]['tick']) and owner[rk[0]['attacker']]!=owner[rk[0]['victim']] else None
        for t in teams:
            v=team_values[t]; win=int(r['winner']==t); side='ct' if r['ct']==t else 't'
            v['round_win'].append(win); v[side+'_win'].append(win)
            pistol=r['round_num'] in (1,13)
            if pistol: v['pistol'].append(win)
            if i and rounds[i-1]['round_num'] in (1,13) and rounds[i-1]['winner']==t:
                v['pistol_conversion'].append(win)
            if opening:
                own=owner[opening['attacker']]==t
                v['opening'].append(int(own)); v['opening_'+side].append(int(own))
                if own: v['five_v_four'].append(win)
            if qc['groups']['economy']:
                own=r['equipment'][t]; enemy=r['equipment'][next(x for x in teams if x!=t)]; diff=own-enemy
                v['equipment_diff'].append(diff)
                if not pistol:
                    buy='full_buy' if own>=config.full_buy else 'eco' if own<=config.eco_max else 'force_buy'
                    v[buy].append(win)
                    if buy=='full_buy': v['full_buy_'+side].append(win)
                    if abs(diff)<=config.equal_tolerance: v['equal_buy'].append(win)
                    if own>=config.full_buy and enemy<=config.eco_max: v['anti_eco'].append(win)
                    if diff>=config.advantage: v['advantage'].append(win)
                    if diff<=-config.advantage: v['disadvantage'].append(win)
        for p in owner:
            pv=player_values[p]
            if opening and p in (opening['attacker'],opening['victim']): pv['opening'].append(int(p==opening['attacker']))
            if qc['groups']['damage']:
                damage=[d for d in card.get('damages',[]) if d['round_num']==r['round_num'] and d['attacker']==p and owner[d['victim']]!=owner[p]]
                pv['adr'].append(sum(d['damage'] for d in damage))
                if all('utility' in d for d in card.get('damages',[])):
                    pv['utility_damage'].append(sum(d['damage'] for d in damage if d['utility']))
            pv['flash_assists'].append(sum(k.get('assister')==p and k.get('assist_flash') is True for k in rk)) if card.get('completeness',{}).get('flash_assists') else None
        for key,pv in pairs.items():
            a,b=key.split('>'); pv['co_round_win'].append(int(r['winner']==owner[a]))
            # Opportunity: teammate B killed by enemy while A alive. Does not assert spatial reachability.
            for k in rk:
                if k['victim']!=b or owner[k['attacker']]==owner[b]: continue
                if any(d['victim']==a and d['tick']<=k['tick'] for d in rk): continue
                subsequent=[d for d in rk if k['tick']<d['tick']<=k['tick']+config.trade_seconds*rate and d['victim']==k['attacker']]
                pv['trade'].append(int(bool(subsequent) and subsequent[0]['attacker']==a))
    result=dict(schema_version=VERSION,config=asdict(config),qc=qc,
                provenance={k:card.get(k) for k in ('match_id','map_id','source_id','demo_hash','parser_version','map_name','patch','end','available_at','authority','matching')},
                teams={},players={},pairs={})
    for t,values in team_values.items():
        result['teams'][t]={k:measure(v,config,k not in ('equipment_diff','round_diff'),len(rounds) if k not in ('map_win','round_diff') else 1) for k,v in values.items()}
    for p,values in player_values.items():
        own_kills=sum(k['attacker']==p and owner[k['victim']]!=owner[p] for k in kills)
        deaths=sum(k['victim']==p for k in kills)
        values.pop('kd')
        result['players'][p]={k:measure(v,config,k=='opening',len(rounds)) for k,v in values.items()}
        result['players'][p]['kd']=dict(value=own_kills/deaths if deaths else None,n=deaths,kills=own_kills,version=VERSION)
    for key,values in pairs.items(): result['pairs'][key]={k:measure(v,config,True,len(rounds)) for k,v in values.items()}
    for p in owner:
        opportunities=[v for key,pv in pairs.items() if key.startswith(p+'>') for v in pv['trade']]
        result['players'][p]['trade']=measure(opportunities,config,True,len(rounds))
    result['content_hash']=hashlib.sha256(json.dumps(result,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return result


def aggregate_history(cards, team_ids, prediction_time, target_match_id, days=90,
                      strict_availability=True, config=EconomyConfig(), roster=None):
    if days not in (30,90,180): raise ValueError('Supported windows: 30/90/180 days')
    target=instant(prediction_time); eligible={}; availability=True
    for card in cards:
        if card.get('match_id')==target_match_id: continue
        end=instant(card['end'])
        if not target-timedelta(days=days)<=end<target: continue
        known=bool(card.get('available_at'))
        if known and instant(card['available_at'])>=target: continue
        if strict_availability and not known: continue
        if not quality_control(card)['qc_passed']: continue
        availability &= known
        key=card['map_id']
        if key in eligible and eligible[key]!=card: raise ValueError('Conflicting repeated map')
        eligible[key]=card
    features=[map_features(c,config) for c in sorted(eligible.values(),key=lambda c:(instant(c['end']),c['map_id']))]
    result=dict(schema_version=VERSION,prediction_time=prediction_time,target_match_id=target_match_id,days=days,
                config=asdict(config),event_time_correct=True,
                availability_verified=bool(features) and availability,strict_availability=strict_availability,teams={},roster=None,
                source_maps=[f['provenance'] for f in features],players={},pairs={})
    # Patch and map are partition keys. Callers cannot silently mix map revisions.
    for t in sorted(set(team_ids)):
        result['teams'][t]={}
        template=('map_win','round_win','ct_win','t_win','full_buy','equal_buy','force_buy','eco','anti_eco','pistol','pistol_conversion','advantage','disadvantage','equipment_diff','round_diff','opening','opening_ct','opening_t','five_v_four','full_buy_ct','full_buy_t')
        for name in template:
            rows=[f['teams'][t][name] for f in features if t in f['teams']]
            n=sum(r['n'] for r in rows); total=sum(r['total'] for r in rows)
            size=sum(r['sample_size'] for r in rows); rate=name not in ('equipment_diff','round_diff')
            result['teams'][t][name]=dict(value=((total+config.prior_alpha)/(n+config.prior_alpha+config.prior_beta) if rate else total/n) if n else None,
                n=n,sample_size=size,missing_fraction=sum(r['value'] is None for r in rows)/len(rows) if rows else 1.0,version=VERSION,
                freshness_days=min(((target-instant(f['provenance']['end'])).total_seconds()/86400 for f in features if t in f['teams']),default=None))
    partitions={}
    for f in features:
        key=f['provenance']['map_name']+'@'+f['provenance']['patch']
        partitions.setdefault(key,[]).append(f['provenance']['map_id'])
    result['map_patch_partitions']=partitions
    result['map_patch_features']={}
    for key,map_ids in partitions.items():
        result['map_patch_features'][key]={}
        subset=[f for f in features if f['provenance']['map_id'] in map_ids]
        for t in sorted(set(team_ids)):
            result['map_patch_features'][key][t]={}
            for name in template:
                rows=[f['teams'][t][name] for f in subset if t in f['teams']]
                n=sum(r['n'] for r in rows); total=sum(r['total'] for r in rows)
                size=sum(r['sample_size'] for r in rows); rate=name not in ('equipment_diff','round_diff')
                result['map_patch_features'][key][t][name]=dict(value=((total+config.prior_alpha)/(n+config.prior_alpha+config.prior_beta) if rate else total/n) if n else None,
                    n=n,sample_size=size,missing_fraction=sum(r['value'] is None for r in rows)/len(rows) if rows else 1.0,version=VERSION)
    # Player/pair outputs remain map-level until a dated, independently known roster exists.
    if roster is not None:
        if instant(roster['known_at'])>=target: raise ValueError('Future roster')
        if not roster.get('source') or not stable_players(roster.get('teams',{})): raise ValueError('Verified dated roster required')
        result['roster']=roster
        for p in sorted(p for players in roster['teams'].values() for p in players):
            history=[f for f in features if p in f['players']]
            result['players'][p]={}
            for window in (5,10,20):
                selected=history[-window:]; metrics={}
                for name in ('adr','opening','utility_damage','flash_assists','trade'):
                    rows=[f['players'][p][name] for f in selected]
                    n=sum(r['n'] for r in rows); total=sum(r['total'] for r in rows)
                    rate=name in ('opening','trade')
                    value=((total+config.prior_alpha)/(n+config.prior_alpha+config.prior_beta) if rate else total/n) if n else None
                    metrics[name]=dict(value=value if len(selected)>=window else None,n=n,maps=len(selected),required_maps=window,version=VERSION)
                deaths=sum(f['players'][p]['kd']['n'] for f in selected)
                kills=sum(f['players'][p]['kd']['kills'] for f in selected)
                metrics['kd']=dict(value=kills/deaths if deaths and len(selected)>=window else None,n=deaths,maps=len(selected),version=VERSION)
                result['players'][p]['last'+str(window)]=metrics|{'maps':len(selected)}
        result['roster_summary']={}
        for team,players in roster['teams'].items():
            result['roster_summary'][team]={}
            for window in (5,10,20):
                values=[result['players'][p]['last'+str(window)]['adr']['value'] for p in players]
                known=[v for v in values if v is not None]
                mean=sum(known)/5 if len(known)==5 else None
                result['roster_summary'][team]['adr_last'+str(window)]=dict(mean=mean,min=min(known) if len(known)==5 else None,
                    max=max(known) if len(known)==5 else None,std=(sum((v-mean)**2 for v in known)/5)**0.5 if mean is not None else None,
                    coverage=len(known)/5)
        players={p for ps in roster['teams'].values() for p in ps}
        for key in sorted({key for f in features for key in f['pairs']}):
            a,b=key.split('>')
            if a not in players or b not in players: continue
            rows=[f['pairs'][key] for f in features if key in f['pairs']]
            result['pairs'][key]={'maps':len(rows)}
            for name in ('trade','co_round_win'):
                n=sum(r[name]['n'] for r in rows); total=sum(r[name]['total'] for r in rows)
                result['pairs'][key][name]=dict(value=(total+config.prior_alpha)/(n+config.prior_alpha+config.prior_beta) if n else None,n=n,maps=len(rows),version=VERSION)
    return result

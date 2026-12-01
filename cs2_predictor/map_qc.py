"""Independent QC contracts for source-native map labels, rounds and events.

Named result consensus is within one source, not independent external verification.
Unresolvable raw rounds do not invalidate a named result; resolved contradictions do.
"""
from collections import Counter, defaultdict
from datetime import timedelta
import math
import re

from .maps import name_key, instant

VERSION='map-qc-v2'


def score_pair(value):
    if not isinstance(value,str):return None
    m=re.fullmatch(r'\s*(\d+)\s*[-:–]\s*(\d+)\s*',value)
    return sorted(map(int,m.groups())) if m else None


def terminal(pair):
    if not pair:return False
    lo,hi=pair
    return (hi==13 and lo<=11) or (hi>=16 and (hi-16)%3==0 and hi-4<=lo<=hi-2)


def assess_map(series,m,payload,event_qc):
    reasons=[];round_reasons=[]
    md=m.get('metadata',{}).get('metadata',{})
    identities=defaultdict(set)
    for t in md.get('teams',[]):
        if t.get('name') and t.get('hltvTeamId'):
            identities[name_key(t['name'])].add('hltv:team:'+str(t['hltvTeamId']))
    # Only explicit source-map team bindings; no current roster or fuzzy aliases.
    for p in md.get('playerTeams',[]):
        if p.get('teamName') and p.get('teamHltvTeamId'):
            identities[name_key(p['teamName'])].add('hltv:team:'+str(p['teamHltvTeamId']))
    names=[series.get('team1',''),series.get('team2','')]
    ids=[next(iter(identities[name_key(n)])) if len(identities[name_key(n)])==1 else None for n in names]
    if len(set(ids))!=2 or None in ids:reasons.append('team_identity_missing_or_conflicting')
    try:
        timestamp=float(series['matchTime'])
        if not math.isfinite(timestamp) or timestamp<=0:raise ValueError()
    except (KeyError,TypeError,ValueError):reasons.append('invalid_series_date')
    if str(m.get('series_id'))!=str(series.get('id')):reasons.append('parent_series_conflict')
    if not m.get('mapName') or payload.get('map')!=m.get('mapName'):reasons.append('map_name_conflict')
    if payload.get('matchorder') is not None and payload['matchorder']!=m.get('mapNumber'):
        reasons.append('map_order_conflict')
    declared=name_key(m.get('winner') or '')
    named=[t for t in m.get('teamStats',[]) if t.get('won') is True]
    losers=[t for t in m.get('teamStats',[]) if t.get('won') is False]
    if (len(named)!=1 or len(losers)!=1 or declared!=name_key(named[0].get('teamName',''))
            or {name_key(t.get('teamName','')) for t in m.get('teamStats',[])}!=set(map(name_key,names))
            or declared not in set(map(name_key,names))):reasons.append('named_winner_conflict')
    winner=ids[list(map(name_key,names)).index(declared)] if declared in list(map(name_key,names)) else None
    catalog_score,raw_score=score_pair(m.get('score')),score_pair(payload.get('final_score'))
    if not terminal(catalog_score):reasons.append('invalid_result_score')
    if raw_score is None:reasons.append('raw_result_score_missing')
    elif raw_score!=catalog_score:reasons.append('raw_result_score_conflict')
    owner={};owner_conflicts=set()
    for p in md.get('playerTeams',[]):
        candidates=identities[name_key(p.get('teamName',''))]
        if len(candidates)==1 and p.get('steamid'):
            team=next(iter(candidates));key=str(p['steamid'])
            if key in owner and owner[key]!=team:owner_conflicts.add(key)
            owner[key]=team
    if owner_conflicts:reasons.append('player_team_conflict')
    counts=Counter();unresolved=[];unscored=[];last=-1
    rounds=payload.get('rounds',[])
    if not rounds:round_reasons.append('rounds_missing')
    for i,r in enumerate(rounds):
        def side(p):
            return p.get('team_num') if p.get('team_num') is not None else {'T':2,'CT':3,'TERRORIST':2,'COUNTER-TERRORIST':3}.get(str(p.get('side','')).upper())
        participants=r.get('start_players',[])
        membership={s:{owner.get(str(p.get('steamid'))) for p in participants if side(p)==s} for s in (2,3)}
        sides_ok=(all(len(membership[s])==1 and None not in membership[s] and sum(side(p)==s for p in participants)==5 for s in (2,3))
                  and membership[2]!=membership[3] and len({p.get('steamid') for p in participants})==10)
        if not sides_ok:round_reasons.append('round_team_membership')
        winning_side=r.get('winner_team_num')
        if winning_side not in (2,3):
            unscored.append(i+1);round_reasons.append('round_winner_missing')
        elif len(membership[winning_side])==1 and None not in membership[winning_side]:
            counts[next(iter(membership[winning_side]))]+=1
        else:unresolved.append(i+1);round_reasons.append('round_winner_identity')
        try:
            if not last<=r['start_tick']<r['end_tick']:raise ValueError()
            last=r['end_tick']
        except (KeyError,TypeError,ValueError):round_reasons.append('round_tick_order')
        if any(type(r.get(k)) not in (float,int) or not math.isfinite(r[k]) or not 0<=r[k]<1e9 for k in ('ct_equip_value','t_equip_value')):
            round_reasons.append('round_economy_missing_or_invalid')
    if [r.get('round_number') for r in rounds]!=list(range(1,len(rounds)+1)):
        round_reasons.append('round_number_sequence')
    canonical={t:counts[t] for t in ids if t}
    fully_resolved=bool(rounds) and not unresolved and not unscored and len(canonical)==2
    raw_corroborated=(len(canonical)==2 and not unresolved and raw_score is not None
                      and sorted(canonical.values())==raw_score)
    if (raw_corroborated and winner is not None and max(canonical,key=canonical.get)==winner
            and named and all(name_key(t.get('teamName',''))==declared for t in named)):
        # Unknown loser-stat names are irrelevant when full raw rounds resolve
        # the two canonical teams and corroborate the explicit named winner.
        reasons=[x for x in reasons if x!='named_winner_conflict']
    if fully_resolved and sorted(canonical.values())!=raw_score:reasons.append('canonical_round_score_conflict')
    if (fully_resolved or raw_corroborated) and len(canonical)==2 and len(set(canonical.values()))==2:
        raw_winner=max(canonical,key=canonical.get)
        if raw_winner!=winner:reasons.append('raw_winner_conflict')
    if not raw_corroborated:round_reasons.append('round_result_not_reconciled')
    # Score orientation comes from an explicit named winner, never display order.
    result_score=canonical if raw_corroborated else ({t:(max(catalog_score) if t==winner else min(catalog_score)) for t in ids} if catalog_score and None not in ids else {})
    return dict(version=VERSION,map_id=m['id'],
                map_result=dict(passed=not reasons,reasons=sorted(set(reasons)),team_ids=ids,winner=winner,score=result_score,
                                evidence_type='raw_rounds_and_named_result' if raw_corroborated else 'named_result_consensus',
                                evidence=dict(named_winner=m.get('winner'),team_stats_winners=[t.get('teamName') for t in named],
                                              unordered_catalog_score=catalog_score,unordered_raw_score=raw_score,
                                              raw_canonical_score=canonical,unresolved_rounds=unresolved,unscored_rounds=unscored)),
                round_stats=dict(passed=not round_reasons,reasons=sorted(set(round_reasons)),
                                 scope='team round wins, per-round CT/T ownership and equipment; no detailed event metrics'),
                full_event=dict(passed=event_qc.get('event_qc_passed') is True,
                                reasons=event_qc.get('qc_errors',[]) or ([] if event_qc.get('event_qc_passed') else ['full_event_not_validated']),
                                source='unchanged_existing_full_event_qc'))


def research_availability(record,payload,series_end=None,delay_hours=48):
    """Completion bounds are explicit. Demo duration is never called wall time."""
    start=instant(record['start'])
    options=[]
    for key in ('ended_at','end_at','completed_at'):
        if payload.get(key):options.append(('raw.'+key,payload[key],'available_after_recorded_map_end'))
    if series_end:options.append(('pandascore.series.end_at',series_end,'available_after_series_end'))
    ready=(payload.get('match_stats') or {}).get('created_at')
    if ready:options.append(('raw.match_stats.created_at',ready,'statistics_ready_timestamp_is_completion_upper_bound'))
    for source,value,assumption in options:
        try:
            when=instant(value)
            if when<=start:continue
            observed=record.get('available_at')
            if observed and when>instant(observed):continue
        except (ValueError,TypeError,AttributeError):continue
        break
    else:
        when=start+timedelta(hours=delay_hours);source='research_fixed_delay'
        assumption=f'series_completed_within_{delay_hours}h'
    return {**record,'availability_mode':'historical-backtest','observed_available_at':record.get('available_at'),
            'ended_at':when.isoformat(),'available_at':when.isoformat(),'availability_source':source,
            'availability_assumption':assumption,'historical_availability_verified':False}


def round_aggregates(m,payload,assessment):
    """Only basic aggregates validated by round-stats, not combat reconstruction."""
    if not assessment['round_stats']['passed']:return {}
    md=m['metadata']['metadata'];by_name={name_key(t['name']):'hltv:team:'+str(t['hltvTeamId']) for t in md.get('teams',[]) if t.get('hltvTeamId')}
    owner={str(p['steamid']):by_name.get(name_key(p.get('teamName',''))) for p in md.get('playerTeams',[]) if p.get('steamid')}
    samples=defaultdict(lambda:defaultdict(list))
    for r in payload['rounds']:
        sides={}
        for p in r['start_players']:
            side=p.get('team_num') or {'T':2,'CT':3,'TERRORIST':2,'COUNTER-TERRORIST':3}.get(str(p.get('side','')).upper())
            sides[side]=owner.get(str(p['steamid']))
        for side,team in sides.items():
            won=int(side==r['winner_team_num']);samples[team]['round_share'].append(won)
            samples[team]['ct_win' if side==3 else 't_win'].append(won)
            if r['ct_equip_value' if side==3 else 't_equip_value']>=20000:samples[team]['fullbuy_win'].append(won)
    return {t:{key:dict(value=sum(v)/len(v),n=len(v)) for key,v in metrics.items() if v} for t,metrics in samples.items() if t}


def player_aggregates(metrics,bindings):
    samples=defaultdict(lambda:defaultdict(list))
    for p in bindings:
        if not p.get('teamHltvTeamId'):continue
        team='hltv:team:'+str(p['teamHltvTeamId'])
        for key in ('adr','trade'):
            v=metrics.get('players',{}).get(str(p.get('steamid')),{}).get(key,{})
            if v.get('n',0)>0 and v.get('value') is not None and math.isfinite(v['value']) and v.get('missing_fraction',0)==0:
                samples[team][key].append(v)
    return {t:{key:dict(value=sum(x['value']*x['n'] for x in vs)/sum(x['n'] for x in vs),n=sum(x['n'] for x in vs)) for key,vs in values.items()} for t,values in samples.items()}

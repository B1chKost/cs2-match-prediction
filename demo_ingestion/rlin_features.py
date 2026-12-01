"""Source-only research diagnostics using the existing29 metric definitions.

This module never asserts independent PandaScore mapping or historical availability.
It does not create a training matrix or write production predictions.
"""
import math
from collections import Counter

from .rlin import orient_score,sha,encoded
from .event_features import _calculate_map_features,EconomyConfig

ADAPTER_VERSION='rlin-source-metrics-v1'


def source_map_metrics(payload,metadata,raw_sha256,config=EconomyConfig()):
    players=metadata.get('metadata',{}).get('playerTeams',[])
    owner={p['steamid']:'hltv:team:'+str(p['teamHltvTeamId']) for p in players if p.get('steamid') and p.get('teamHltvTeamId')}
    source_qc=orient_score(payload,owner)
    if not source_qc['event_qc_passed']:raise ValueError('Source event QC refused: '+','.join(source_qc['errors']))
    teams={t:sorted(p for p in owner if owner[p]==t) for t in set(owner.values())}
    card=dict(match_id='rlin:series:'+str(metadata.get('metadata',{}).get('hltvMatchId')),
        map_id='rlin:'+metadata['matchId'],source_id='cs.rlin.dev',demo_hash=raw_sha256,
        parser_version=None,source_parser_version=None,adapter_version=ADAPTER_VERSION,
        map_name=payload['map'],patch=payload.get('replay3d',{}).get('patchVersion'),
        start=None,end=None,available_at=None,teams=teams,score=source_qc['score'],winner=source_qc['winner'],
        mapping_verified=False,authority=None,rounds=[],kills=[],damages=[],completeness={})
    excluded=Counter();kill_safe=True;damage_safe=True
    def side(p):
        if p.get('team_num') in (2,3):return p['team_num']
        return {'CT':3,'COUNTER-TERRORIST':3,'T':2,'TERRORIST':2}.get(str(p.get('side','')).upper())
    rates={r.get('serverClock',{}).get('tickRate',64) for r in payload['rounds']}
    if len(rates)!=1 or not all(isinstance(v,(int,float)) and v>0 for v in rates):raise ValueError('Unknown tick rate contract')
    card['tick_rate']=next(iter(rates))
    all_flash_flags=True
    for r in payload['rounds']:
        n=r['round_number'];end=r.get('round_end_tick',r['end_tick']);freeze=r['freeze_end_tick']
        by_side={s:next(iter({owner[p['steamid']] for p in r['start_players'] if side(p)==s})) for s in (2,3)}
        card['rounds'].append(dict(round_num=n,start_tick=r['start_tick'],freeze_end_tick=freeze,end_tick=end,
            ct=by_side[3],t=by_side[2],winner=by_side[r['winner_team_num']],participants=teams,
            equipment={by_side[3]:r.get('ct_equip_value'),by_side[2]:r.get('t_equip_value')}))
        for e in r.get('kill_feed',[]):
            if not freeze<=e['tick']<=end:excluded['post_or_pre_live_kills']+=1;continue
            attacker=e.get('killer_steamid',e.get('attacker_steamid'));victim=e.get('victim_steamid')
            if attacker not in owner or victim not in owner:
                excluded['unresolved_kill_actor']+=1;kill_safe=False;continue
            all_flash_flags&='assistedflash' in e
            card['kills'].append(dict(round_num=n,tick=e['tick'],attacker=attacker,victim=victim,
                assister=e.get('assister_steamid'),assist_flash=e.get('assistedflash')))
        for e in r.get('damage_events',[]):
            if not freeze<=e['tick']<=end:excluded['post_or_pre_live_damage']+=1;continue
            attacker=e.get('attacker_steamid');victim=e.get('user_steamid',e.get('victim_steamid'));amount=e.get('dmg_health')
            if attacker not in owner or victim not in owner:
                excluded['unresolved_damage_actor']+=1;damage_safe=False;continue
            if type(amount) not in (int,float) or not math.isfinite(amount) or not 0<=amount<=100:
                excluded['invalid_damage_amount']+=1;damage_safe=False;continue
            card['damages'].append(dict(round_num=n,tick=e['tick'],attacker=attacker,victim=victim,damage=amount,
                utility=e.get('weapon') in ('hegrenade','inferno','molotov')))
    qc=dict(qc_passed=False,ml_ready=False,independent_map_verified=False,source_event_qc=source_qc,
        errors=['independent_pandascore_map_verification_unavailable'],
        groups=dict(economy=source_qc['groups']['economy'],damage=source_qc['groups']['damage'] and damage_safe))
    card['completeness']['flash_assists']=all_flash_flags and kill_safe
    result=_calculate_map_features(card,qc,config)
    # If a combat actor is unknown, no filtered partial stream is passed off as
    # complete opening/KD/trade data. Economy/team outcomes remain observable.
    if not kill_safe:
        names={'opening','opening_ct','opening_t','five_v_four','kd','trade','flash_assists'}
        for section in ('teams','players','pairs'):
            for metrics in result[section].values():
                for name,v in metrics.items():
                    if name in names:v.update(value=None,n=0,missing_fraction=1.0)
    result.update(research_only=True,ml_ready=False,independent_map_verified=False,
        availability_verified=False,feature_use='descriptive_source_map_only',adapter_version=ADAPTER_VERSION,
        excluded_from_metrics=dict(excluded),source_rounds=len(payload['rounds']))
    result.pop('content_hash',None);result['content_hash']=sha(encoded(result).encode())
    return result

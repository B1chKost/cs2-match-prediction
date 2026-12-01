"""Observation-only HLTV match intake; no model, network or journal registration."""
from copy import deepcopy
from datetime import datetime,timezone
import math
import re
from urllib.parse import urlparse

SCHEMA='hltv-match-source-observation-v1'


def instant(value):
    try:at=datetime.fromisoformat(str(value).replace('Z','+00:00'))
    except (TypeError,ValueError) as exc:raise ValueError('Invalid observation time') from exc
    if at.tzinfo is None:raise ValueError('Timezone required')
    return at.astimezone(timezone.utc)


def finite_facts(value):
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('Nonfinite observed fact')
    if isinstance(value,dict):
        for child in value.values():finite_facts(child)
    elif isinstance(value,list):
        for child in value:finite_facts(child)


def validate_stat(row):
    validate_player_id(row.get('player_id'))
    for key in ('rating','adr','kpr','dpr','multi_kill_rating'):
        value=row.get(key)
        if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float)) or value<0):
            raise ValueError('Invalid '+key)
    value=row.get('kast_percent')
    if value is not None and (not isinstance(value,(int,float)) or not 0<=value<=100):raise ValueError('Invalid KAST unit')
    value=row.get('swing_percentage_points')
    if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float))):raise ValueError('Invalid Swing unit')
    shown=row.get('swing_display')
    if shown is not None:
        if not isinstance(shown,str) or not shown.endswith('%'):raise ValueError('Require displayed Swing percent unit')
        try:parsed=float(shown[:-1])
        except ValueError as exc:raise ValueError('Invalid displayed Swing') from exc
        if not math.isfinite(parsed) or value is None or abs(parsed-value)>1e-9:raise ValueError('Swing display/value unit mismatch')
    if row.get('rating_label')=='Rating' and row.get('rating_version') is not None:
        raise ValueError('Do not infer a Rating version from an unspecified label')


def validate_player_id(value):
    if value is not None and (not isinstance(value,str) or not re.fullmatch(r'hltv:player:[1-9]\d*',value)):
        raise ValueError('Invalid stable HLTV player ID')


def normalize_match_observation(record):
    row=deepcopy(record);finite_facts(row)
    parsed=urlparse(row['source_url']);match=re.fullmatch(r'/matches/(\d+)(?:/[^/]+)?/?',parsed.path)
    if (row.get('schema')!=SCHEMA or not match or parsed.scheme!='https'
            or parsed.hostname not in ('hltv.org','www.hltv.org')
            or row.get('source_match_id')!='hltv:match:'+match[1]):raise ValueError('Wrong HLTV source identity/schema')
    observed=instant(row['observed_at']);row['observed_at']=observed.isoformat()
    if row.get('match_status') not in ('upcoming','live','finished','unknown'):raise ValueError('Unknown source status')
    if row.get('admitted_for_training') is not False:raise ValueError('Observation intake cannot authorize training')
    if row.get('historical_availability_verified') is not False:raise ValueError('Historical availability requires a different verified capture contract')
    start=instant(row['start_at']) if row.get('start_at') else None
    end=instant(row['end_at']) if row.get('end_at') else None
    if end and (end>observed or (start and end<=start)):raise ValueError('Invalid observed completion time')
    row['historical_prematch_available']=False
    row['timing_verified']=bool(start)
    veto=row.get('veto') or dict(kind='missing',source_labels=[],steps=[])
    kind=veto.get('kind');steps=veto.get('steps',[])
    if kind not in ('missing','simulated','actual_as_displayed'):raise ValueError('Unknown veto evidence kind')
    simulated=any('simulat' in str(label).casefold() for label in veto.get('source_labels',[]))
    if kind=='actual_as_displayed' and simulated:raise ValueError('A simulated source cannot become an actual veto')
    if kind=='actual_as_displayed' and any(step.get('probability_percent') is not None for step in steps):
        raise ValueError('probabilistic simulated steps cannot become an actual veto')
    orders=[step.get('order') for step in steps]
    if any(type(order) is not int or order<1 for order in orders) or len(set(orders))!=len(orders):raise ValueError('Invalid veto order')
    for step in steps:
        probability=step.get('probability_percent')
        if probability is not None and (not isinstance(probability,(int,float)) or not 0<=probability<=100):
            raise ValueError('Invalid simulated veto probability')
    row['veto']={**veto,'actual_steps':steps if kind=='actual_as_displayed' else [],
        'simulation_steps':steps if kind=='simulated' else []}
    row['veto'].pop('steps',None)
    row['played_fives']=[]
    for lineup in row.get('lineups',[]):
        players=lineup.get('players',[]);keys=[player.get('player_id') for player in players]
        for player_id in keys:validate_player_id(player_id)
        names=[player.get('nick') for player in players]
        if len(names)!=len(set(names)) or len(players)>5:raise ValueError('Invalid/ambiguous observed lineup')
        if lineup.get('kind') not in ('listed','played_boxscore'):raise ValueError('Unknown lineup evidence kind')
        confirmed=bool(lineup['kind']=='played_boxscore' and row['match_status']=='finished'
            and lineup.get('source_scope_verified') is True and len(keys)==5 and all(keys) and len(set(keys))==5)
        lineup['confirmed_played_five']=confirmed
        if confirmed:row['played_fives'].append(deepcopy(lineup))
    stats=row.get('player_stats')
    if stats is not None:
        players=stats.get('rows',[]);expected=stats.get('expected_rows',10)
        if type(expected) is not int or expected<0 or len(players)>expected:raise ValueError('Invalid stat coverage')
        keys=[(player.get('team_id'),player.get('nick')) for player in players]
        if len(set(keys))!=len(keys):raise ValueError('Ambiguous player stat rows')
        for player in players:validate_stat(player)
        stats['missing_player_rows']=expected-len(players)
        # This schema deliberately has no model-history promotion path.
        stats['eligible_for_model_history']=False
    highlights=row.get('highlighted_profiles',[])
    keys=[(player.get('team_name'),player.get('nick')) for player in highlights]
    if len(set(keys))!=len(keys):raise ValueError('Ambiguous highlighted player profiles')
    for player in highlights:validate_stat(player)
    return row


def observed_context(records,as_of,target_match_id):
    at=instant(as_of);by_match={}
    for original in records:
        if instant(original['observed_at'])>=at:continue
        row=normalize_match_observation(original);key=row['source_match_id'];old=by_match.get(key)
        if old and old['observed_at']==row['observed_at'] and old!=row:raise ValueError('Ambiguous simultaneous observations')
        if old is None or instant(old['observed_at'])<instant(row['observed_at']):by_match[key]=row
    target=by_match.pop(target_match_id,None);status='not_observed'
    if target:
        started=target.get('start_at') and instant(target['start_at'])<=at
        if target['match_status'] in ('live','finished') or started:target=None;status='already_started_or_resolved'
        else:status='observed_unresolved'
    return dict(as_of=at.isoformat(),target_status=status,target=target,
        history=[by_match[key] for key in sorted(by_match)],admitted_for_training=False)

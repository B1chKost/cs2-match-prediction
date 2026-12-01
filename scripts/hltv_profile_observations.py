"""Observed HLTV profile facts, isolated from model features and frozen studies."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import math
import re
from urllib.parse import urlparse

SCHEMA='hltv-player-profile-observation-v1'
SKILLS=('firepower','entrying','trading','opening','closing','sniping','utility')


def instant(value):
    try:at=datetime.fromisoformat(str(value).replace('Z','+00:00'))
    except (TypeError,ValueError) as exc:raise ValueError('Invalid observation timestamp') from exc
    if at.tzinfo is None:raise ValueError('Observation timestamp must include timezone')
    return at.astimezone(timezone.utc)


def source_id(url,kind):
    parsed=urlparse(url)
    match=re.fullmatch('/'+kind+r'/(\d+)/[^/]+',parsed.path)
    if parsed.scheme!='https' or parsed.hostname not in ('www.hltv.org','hltv.org') or not match:
        raise ValueError('Require an exact official HLTV '+kind+' URL')
    return 'hltv:'+kind+':'+match[1]


def number(block,label,*,score=False,required=False):
    values=re.findall(r'^'+re.escape(label)+r'[ \t]*\r?\n[ \t\r\n]*([^\r\n]+)',block,re.MULTILINE|re.IGNORECASE)
    if len(values)>1 or (required and not values):raise ValueError('Missing or ambiguous '+label)
    if not values:return None
    token=values[0].strip()
    if token in ('—','–','-','N/A'):return None
    if score:
        if not token.endswith('/100'):raise ValueError('Wrong skill score units')
        token=token[:-4].strip()
    try:value=float(token)
    except ValueError as exc:raise ValueError('Invalid '+label) from exc
    if not math.isfinite(value) or value<0 or (score and value>100):raise ValueError('Invalid '+label)
    return value


def parse_profile(text,source_url,observed_at,*,expected_nick):
    player=source_id(source_url,'player');at=instant(observed_at)
    plain=re.sub(r'^L\d+: ?', '',text,flags=re.MULTILINE)
    headers=list(re.finditer(r'^## ([^\n]+?) statistics\(Past 3 months\s*[•·]\s*(\d+) maps?\)',plain,re.MULTILINE))
    if len(headers)!=1 or headers[0][1].strip().casefold()!=expected_nick.strip().casefold():
        raise ValueError('Wrong profile nickname or metric window')
    header=headers[0];block=plain[header.end():].split('\n## ',1)[0]
    rating=number(block,'Rating 3.0',required=True)
    return dict(schema=SCHEMA,player_id=player,nick=header[1].strip(),source_url=source_url,
        observed_at=at.isoformat(),scope='past_3_months_as_displayed',window_start=None,window_end=None,
        maps=int(header[2]),rating_3_0=rating,skills={key:number(block,key,score=True) for key in SKILLS},
        role=None,swing=None,source_text_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest())


def validate_observation(row):
    """Reject scope/identity/units drift when loading already structured facts."""
    if (row.get('schema')!=SCHEMA or row.get('scope')!='past_3_months_as_displayed'
            or source_id(row.get('source_url',''),'player')!=row.get('player_id')
            or type(row.get('maps')) is not int or row['maps']<0
            or row.get('role') is not None or row.get('swing') is not None):
        raise ValueError('Incompatible observed player scope, identity or groups')
    skills=row.get('skills',{})
    if not isinstance(skills,dict):raise ValueError('Invalid observed skill groups')
    for label,value,ceiling in [('rating_3_0',row.get('rating_3_0'),None),
                               *((key,skills.get(key),100) for key in SKILLS)]:
        if value is None:continue
        if (type(value) not in (int,float) or not math.isfinite(value)
                or value<0 or (ceiling is not None and value>ceiling)):
            raise ValueError('Invalid observed '+label)


def roster_context(observations,roster,as_of):
    at=instant(as_of)
    members=roster['player_ids']
    if (roster.get('schema')!='hltv-starter-roster-v1' or len(members)!=5 or len(set(members))!=5
            or any(not re.fullmatch(r'hltv:player:\d+',key) for key in members)
            or source_id(roster['source_url'],'team')!=roster['team_id']
            or roster.get('confirmed_match_lineup') is not False):
        raise ValueError('Require five unique observed starters, without a match confirmation claim')
    captured=instant(roster['observed_at'])
    result=dict(team_id=roster['team_id'],as_of=at.isoformat(),confirmed_match_lineup=False,members=[],covered_players=0)
    if captured>=at:return {**result,'status':'not_yet_observed'}
    prior={}
    for row in observations:
        when=instant(row['observed_at'])
        if when>=at or row.get('player_id') not in members:continue
        validate_observation(row)
        key=(row['player_id'],when)
        if key in prior and prior[key]!=row:raise ValueError('Ambiguous simultaneous profile observations')
        prior[key]=row
    for player in members:
        candidates=[(time,row) for (key,time),row in prior.items() if key==player]
        latest=max(candidates,key=lambda item:item[0]) if candidates else None
        result['members'].append(dict(player_id=player,profile=deepcopy(latest[1]) if latest else None,
            age_days=(at-latest[0]).total_seconds()/86400 if latest else None))
        result['covered_players']+=int(latest is not None)
    return {**result,'status':'observed_team_starters','roster_observed_at':captured.isoformat()}

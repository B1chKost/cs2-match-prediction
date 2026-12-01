"""Versioned source-reported aggregates; no reconstruction of missing events."""
from collections import defaultdict
import math

import numpy as np
import pandas as pd

from cs2_predictor.maps import instant,name_key
from scripts.map_native_models import NativeMapCatBoost

SOURCE_COLUMNS=['source_adr_'+kind+'_'+side for kind in ('value','rounds','maps') for side in ('a','b')]+['source_adr_diff']


def source_adr_observation(record, source_map):
    if record.get('qc_passed') is not True:
        raise ValueError('Require independently admitted map label')
    if source_map['id']!=record['id']:
        raise ValueError('Wrong source map')
    scores=record.get('round_score',{})
    if set(scores)!={record['team_a'],record['team_b']} or any(type(v) is not int or v<0 for v in scores.values()) or sum(scores.values())<=0:
        return {}
    metadata=source_map.get('metadata',{}).get('metadata',{})
    bindings=defaultdict(set)
    for r in metadata.get('teams',[]):
        if r.get('name') and r.get('hltvTeamId'):
            bindings[name_key(r['name'])].add('hltv:team:'+str(r['hltvTeamId']))
    for r in metadata.get('playerTeams',[]):
        if r.get('teamName') and r.get('teamHltvTeamId'):
            bindings[name_key(r['teamName'])].add('hltv:team:'+str(r['teamHltvTeamId']))
    values=defaultdict(list)
    for r in source_map.get('teamStats',[]):
        identities=bindings[name_key(r.get('teamName',''))]
        if len(identities)!=1:continue
        values[next(iter(identities))].append(r.get('adr'))
    result={}
    for team in (record['team_a'],record['team_b']):
        if len(values[team])!=1:continue
        value=values[team][0]
        # Conservative per-player health ceiling; this is a source-reported
        # team mean, not our recomputation from a partial damage stream.
        if type(value) in (int,float) and math.isfinite(value) and 0<=value<=500:
            result[team]=dict(value=float(value),rounds=sum(scores.values()))
    return result


def source_adr_features(target, history):
    at=instant(target['start'])
    prior=[r for r in history if r.get('source_kind')=='rlin_map' and r.get('qc_passed') is True
        and r['series_id']!=target['series_id'] and r.get('ended_at') and r.get('available_at')
        and instant(r['ended_at'])<at and instant(r['available_at'])<at]
    result={}
    for side in ('a','b'):
        observations=[r.get('source_adr',{}).get(target['team_'+side]) for r in prior]
        observations=[r for r in observations if r and r['rounds']>0]
        rounds=sum(r['rounds'] for r in observations)
        result['source_adr_value_'+side]=sum(r['value']*r['rounds'] for r in observations)/rounds if rounds else np.nan
        result['source_adr_rounds_'+side]=rounds
        result['source_adr_maps_'+side]=len(observations)
    result['source_adr_diff']=result['source_adr_value_a']-result['source_adr_value_b']
    return result


class SourceMapCatBoost(NativeMapCatBoost):
    def __init__(self):super().__init__('context')

    def matrix(self,rows):
        base=super().matrix(rows)
        values=pd.DataFrame([{k:r['features'].get(k,np.nan) for k in SOURCE_COLUMNS} for r in rows],columns=SOURCE_COLUMNS).astype(float)
        if np.isinf(values.to_numpy()).any():raise ValueError('Infinite source aggregate')
        return pd.concat([base,values,values.isna().astype(float).add_suffix('__missing')],axis=1)

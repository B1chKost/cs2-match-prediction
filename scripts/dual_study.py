"""Separate frozen prospective study; never writes production or v3 journal."""
from datetime import timedelta
import pandas as pd


def study_window(frozen_at):
    frozen=pd.Timestamp(frozen_at)
    if frozen.tzinfo is None:raise ValueError('Aware freeze timestamp required')
    start=(frozen.tz_convert('UTC')+pd.Timedelta(days=1)).ceil('D')
    return dict(start=start.isoformat(),end=(start+pd.Timedelta(days=60)).isoformat(),
        primary_minimum_series=200,target_series=300,horizon_minutes=30,tolerance_seconds=120)


def prediction_due(target,now,window):
    at,start=pd.Timestamp(now),pd.Timestamp(target['start'])
    if at.tzinfo is None or start.tzinfo is None:raise ValueError('Aware study times required')
    if not pd.Timestamp(window['start'])<=start<pd.Timestamp(window['end']):return False
    if target.get('status')!='not_started' or target.get('winner') is not None or target.get('end') is not None:return False
    return at<start and abs((start-at).total_seconds()-1800)<=window['tolerance_seconds']


def admit_context(kind,payload,asof):
    timestamp=payload.get('captured_at') or payload.get('available_at')
    if timestamp is None:return dict(available=False,reason='availability_unproven')
    at,seen=pd.Timestamp(asof),pd.Timestamp(timestamp)
    if seen.tzinfo is None or at.tzinfo is None or seen>at:return dict(available=False,reason='not_available_at_forecast')
    if kind=='lineup':
        players=payload.get('player_ids',[])
        five=len(players)==5 and len(set(players))==5
        return dict(available=True,kind='confirmed_five' if five else 'announced_pool',confirmed_five=five,
                    players=len(players),captured_at=seen.isoformat())
    return dict(available=True,kind=kind,captured_at=seen.isoformat())

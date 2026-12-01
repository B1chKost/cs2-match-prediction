"""On-demand inference from local frozen series/map weights and observed fixtures."""
from pathlib import Path
from collections import defaultdict, deque
from functools import cache
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.maps import combined_features, history_features
from scripts.baseline_research_models import apply_policy
from scripts.map_native_models import partial_map_features
from scripts.map_source_aggregates import source_adr_features
from cs2_predictor.features import FeatureState, elo_probability
from scripts.run_baseline_research import sha
from scripts.run_map_native_missing import read
from scripts.top60_runtime import ROOT
from scripts.vrs_residual_models import latent_map_probability
from scripts.vrs_strength_models import vrs_features
from scripts.vrs_top60_watch import focus_snapshot


# Three uniquely matched BO3s at BLAST Open Porto (2396927, 2396936, 2396942).
# The reviewed PandaScore ID is the senior roster. Academy and Prospect have separate IDs.
_REVIEWED_TEAMS = {'pandascore:136497': 'hltv:team:13117'}


def workbench_team(key):
    return _REVIEWED_TEAMS.get(key, key)


def map_team_ids(row):
    return {**row, 'team_a': workbench_team(row['team_a']), 'team_b': workbench_team(row['team_b'])}


def workbench_snapshot(snapshot):
    teams = snapshot['teams'].copy()
    for old, new in _REVIEWED_TEAMS.items():
        if old in teams:
            observation = teams.pop(old)
            if new in teams and teams[new] != observation:
                del teams[new]
            else:
                teams[new] = observation
    return {**snapshot, 'teams': teams}


def upcoming(collector, state, at):
    matches = {}
    snapshots = [workbench_snapshot(s) for s in state['snapshots']]
    for raw in state['cache']['upcoming']:
        try:
            t = collector.normalized_target(raw, state['cache']['available_at'])
            names = {collector.team(o['opponent']['id']): o['opponent']['name'] for o in raw['opponents']}
            labels = [names[t['team_a']], names[t['team_b']]]
        except (ValueError, TypeError, KeyError):
            continue
        if (t['status'] != 'not_started' or t['winner'] is not None or t['end'] is not None
                or t['best_of'] not in (1, 3, 5) or t['team_a'] == t['team_b']
                or t['source_key'] in state['observed'] or pd.Timestamp(t['start']) <= at):
            continue
        focus = focus_snapshot(t, snapshots, at, lambda team: workbench_team(collector.canonical_team(team)))
        frozen_focus = focus_snapshot(t, state['snapshots'], at, collector.canonical_team)
        matches[t['source_key']] = dict(target=t, names=labels, focus=focus, study_eligible=frozen_focus['eligible'])
    return matches


def fixture_for_target(collector, state, target):
    cache = state['cache']
    rows = [r for r in cache['upcoming'] if 'pandascore:'+str(r['id']) == target['source_key']]
    if len(rows) != 1:
        raise ValueError('Матч отсутствует или продублирован в расписании.')
    raw = rows[0]
    current = collector.normalized_target(raw, cache['available_at'])
    if any(current[k] != target[k] for k in ('source_key', 'team_a', 'team_b', 'start', 'best_of')):
        raise ValueError('Участники, формат или время матча изменились.')
    return dict(id=raw['id'], begin_at=target['start'], number_of_games=raw['number_of_games'],
                opponents=[{'opponent': {'id': o['opponent']['id']}} for o in raw['opponents']])


def preview(collector, source_key, state=None, item=None):
    if state is None:
        state = collector.state()
    now = collector.clock()
    if item is None:
        item = upcoming(collector, state, now).get(source_key)
    if item is None or pd.Timestamp(item['target']['start']) <= now:
        raise ValueError('Матч уже начался или исчез из актуального расписания.')
    view = model_view(collector, state, source_key, item, now)
    if collector.clock() >= pd.Timestamp(item['target']['start']):
        raise ValueError('Матч начался во время расчёта.')
    view['fixture'] = fixture_for_target(collector, state, item['target'])
    return view


def running_view(collector, raw):
    at = pd.Timestamp(raw.get('begin_at'))
    opponents = [o['opponent'] for o in raw.get('opponents', []) if o.get('opponent')]
    if (pd.isna(at) or at.tzinfo is None or at > collector.clock()
            or at <= pd.Timestamp(collector.protocol['frozen_at']) or raw.get('status') != 'running'
            or raw.get('number_of_games') not in (1, 3, 5) or len(opponents) != 2
            or opponents[0]['id'] == opponents[1]['id']):
        raise ValueError('Для live нужны начавшаяся серия, две команды и известный BO.')
    key = 'pandascore:'+str(raw['id'])
    target = dict(source_key=key, start=at.isoformat(), best_of=raw['number_of_games'],
                  tier=(raw.get('tournament') or {}).get('tier'), team_a=collector.team(opponents[0]['id']),
                  team_b=collector.team(opponents[1]['id']))
    item = dict(names=[o['name'] for o in opponents], target=target)
    return model_view(collector, collector.state(), key, item, at)


def replay_target(history, target):
    """Reproduce the frozen rich_replay target row without materializing past feature rows."""
    at = pd.Timestamp(target['start'])
    events = []
    for row in history:
        end = pd.Timestamp(row['end'])
        if end < at:
            m = SimpleNamespace(**row)
            events.extend(((pd.Timestamp(m.start), 0, m.id, m), (end, 1, m.id, m)))
    state = FeatureState()
    snapshots = {}
    residuals = defaultdict(lambda: deque(maxlen=50))
    for time, ended, mid, m in sorted(events, key=lambda event: event[:3]):
        if not ended:
            snapshots[mid] = (state.ratings[m.team_a], state.ratings[m.team_b])
            continue
        ratings = snapshots.pop(mid)
        residual = int(m.winner == m.team_a) - elo_probability(*ratings)
        residuals[m.team_a].append((time, residual))
        residuals[m.team_b].append((time, -residual))
        state.update(m, ratings)
    m = SimpleNamespace(**target)
    values, count = state.features(m)
    for side, team in [('a', m.team_a), ('b', m.team_b)]:
        records = state.history[team]
        recent = records[-50:]
        weights = np.array([np.exp(-(at-r.end).total_seconds()/86400/90) for r in recent])
        errors = residuals[team]
        rw = np.array([np.exp(-(at-t).total_seconds()/86400/90) for t, _ in errors])
        values.update({f'history_total_{side}': len(records), f'rating_{side}': state.ratings[team],
                       f'uncertainty_{side}': 400/np.sqrt(len(records)+1),
                       f'ewma_form_{side}': (float(np.dot(weights, [r.win for r in recent]))+1)/(weights.sum()+2),
                       f'opponent_residual_{side}': float(np.dot(rw, [r for _, r in errors])/(rw.sum()+2))})
    return pd.DataFrame([dict(id=m.id, start=m.start, end=m.end, y=int(m.winner == m.team_a),
                              history_count=count, **values)]).set_index('id')


def map_rows(target, history, model):
    """Share series-level features while recomputing only map-specific history fields."""
    maps = [r for r in history if r.get('source_kind') == 'rlin_map']
    rows = []
    for name in model.maps_:
        row = dict(target, id=target['series_id']+':'+name, map_name=name)
        if not rows:
            shared = {**combined_features(row, history), **partial_map_features(row, maps),
                      **source_adr_features(row, maps)}
            features = shared
        else:
            specific = history_features(row, maps)
            # combined_features uses PandaScore Elo in place of map-history Elo.
            specific.pop('elo_diff')
            features = {**shared, **specific}
        rows.append(dict(row, schema=model.schema_, features=features))
    return rows


def input_record(frame):
    # Keep native missing values as JSON null. Probe metadata includes a synthetic label.
    fields = frame.drop(columns=['y', 'end'], errors='ignore')
    return fields.astype(object).where(fields.notna(), None).to_dict('records')[0]


def model_view(collector, state, source_key, item, now):
    target = item['target']
    @cache
    def canonical(team):
        return workbench_team(collector.canonical_team(team))

    a, b = canonical(target['team_a']), canonical(target['team_b'])
    cutoff = now.isoformat()
    cb_early, early, local = collector._history(state, now)
    probe = dict(target, id=-900000001, start=cutoff, end='2099-01-01T00:00Z',
                 winner=target['team_a'], status='finished')

    def replay(history):
        return replay_target([*history, *local], probe)

    cb = replay(cb_early)
    cb_p = float(collector.cb.predict(cb)[0])
    bt = replay(early).assign(team_a=target['team_a'], team_b=target['team_b'])
    bo_p = float(apply_policy(collector.bo.predict(bt), bt, 'smooth')[0])
    control = (cb_p + bo_p) / 2
    snapshots = sorted((workbench_snapshot(s) for s in state['snapshots'] if pd.Timestamp(s['captured_at']) < now
                        and pd.Timestamp(s['nominal_date']) <= now),
                       key=lambda s: (pd.Timestamp(s['nominal_date']), pd.Timestamp(s['captured_at'])), reverse=True)
    features = vrs_features(dict(start=cutoff, team_a=a, team_b=b), snapshots)
    frame = pd.DataFrame([dict(features, best_of=target['best_of'])])
    vrs = float(collector.model.predict(frame, [control])[0])
    series = {'CatBoost': cb_p, 'Сила команд с учётом BO': bo_p, 'Контроль': control,
              'VRS': vrs, 'Ансамбль VRS + контроль': (control+vrs)/2}
    directory = Path(collector.protocol['baseline_study'])
    if sha(directory/'map_cb.joblib') != read(directory/'artifact_hashes.json')['map_cb.joblib']:
        raise ValueError('Map artifact hash mismatch')
    model = joblib.load(directory/'map_cb.joblib')
    scale = joblib.load(ROOT/'reports/vrs_residual_maps_20261117_v1/run/map_fold3_vrs_scale.joblib')
    if any(pd.Timestamp(m.cutoff_) >= now for m in (collector.cb, collector.bo, collector.model, scale)):
        raise ValueError('Model not available at cutoff')
    history = [map_team_ids(r) for r in collector.inputs['map_records']]
    for r in [*early, *local]:
        history.append(dict(id=r['source_key'], series_id=r['source_key'], source_kind='pandascore',
                            map_name=None, team_a=canonical(r['team_a']), team_b=canonical(r['team_b']),
                            team_a_win=int(r['winner']==r['team_a']), start=r['start'], ended_at=r['end'],
                            available_at=r.get('available_at') or collector.inputs['available_at']))
    rows = map_rows(dict(series_id=source_key, start=cutoff, team_a=a, team_b=b), history, model)
    bo_map = float(collector.bo.predict(bt.assign(best_of=1))[0])
    vrs_map = float(latent_map_probability(frame, scale.theta_, [bo_map])[0])
    maps = {r['map_name']: {'CatBoost карты': float(p), 'Контроль карты': (float(p)+bo_map)/2,
                            'VRS карты': vrs_map, 'Ансамбль VRS + CatBoost': (float(p)+vrs_map)/2}
            for r, p in zip(rows, model.predict(rows), strict=True)}
    inputs = dict(series_cb=input_record(cb), series_bo=input_record(bt), vrs=input_record(frame),
                  map_schema=model.schema_, maps={r['map_name']: {k: None if pd.isna(v) else v
                  for k,v in r['features'].items()} for r in rows})
    return dict(**item, as_of=cutoff, series=series, maps=maps, inputs=inputs,
                both_vrs=bool(features['vrs_covered_a'] and features['vrs_covered_b']))

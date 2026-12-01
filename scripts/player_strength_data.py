"""Experimental source player aggregates; never a production/event schema.

The rlin rating and swing are approximations. These checks establish internal
boxscore consistency, not equivalence to HLTV or admission to event training.
"""
from collections import Counter, defaultdict
from math import exp, isfinite
import re

import numpy as np
import pandas as pd

from cs2_predictor.maps import instant, name_key

SCHEMA = 'player-aggregate-pre-match-v1'
ROSTER_KINDS = ('player_lineup_source', 'player_lineup_age', 'player_identity_known',
                'player_covered', 'player_history_rounds', 'player_history_maps',
                'player_retained', 'player_transfers', 'player_swing_covered', 'player_swing_rounds')
RATING_KINDS = ('player_rating_mean', 'player_rating_max', 'player_rating_std',
                'player_adr_mean', 'player_kast_mean', 'player_opening_activity',
                'player_opening_net', 'player_trade_rate', 'player_opponent_points',
                'player_map_rating')
SWING_KINDS = ('player_swing_mean', 'player_swing_max', 'player_swing_std', 'player_map_swing')
KINDS = ROSTER_KINDS + RATING_KINDS + SWING_KINDS


def finite(value, lower, upper):
    return type(value) in (int, float) and isfinite(value) and lower <= value <= upper


def player_observation(record, source_map):
    def reject(reason):
        return dict(passed=False, swing_passed=False, reason=reason)

    if record.get('source_kind') != 'rlin_map' or record.get('qc_passed') is not True:
        return reject('unadmitted_map_label')
    if source_map.get('id') != record['id']:
        return reject('wrong_map_id')
    scores = record.get('round_score', {})
    if (set(scores) != {record['team_a'], record['team_b']}
            or any(type(v) is not int or v < 0 for v in scores.values()) or sum(scores.values()) <= 0):
        return reject('invalid_round_score')
    rounds = sum(scores.values())
    metadata = source_map.get('metadata') or {}
    players = metadata.get('players', [])
    ids = [str(p.get('steamid', '')) for p in players]
    if len(ids) != 10 or len(set(ids)) != 10 or any(not i.isdigit() for i in ids):
        return reject('not_ten_unique_players')
    if any(p.get('rounds_played') != rounds for p in players):
        return reject('incomplete_round_coverage')
    links = defaultdict(list)
    for link in metadata.get('metadata', {}).get('playerTeams', []):
        links[str(link.get('steamid'))].append(link)
    if any(len(links[i]) != 1 for i in ids):
        return reject('missing_or_ambiguous_player_binding')
    by_id = {i: links[i][0] for i in ids}
    hltv_ids = [str(by_id[i].get('hltvPlayerId', '')) for i in ids]
    if len(set(hltv_ids)) != 10 or any(not i.isdigit() for i in hltv_ids):
        return reject('invalid_hltv_player_identity')
    team_by_id = {i: 'hltv:team:' + str(by_id[i].get('teamHltvTeamId')) for i in ids}
    if set(team_by_id.values()) != set(scores) or sorted(Counter(team_by_id.values()).values()) != [5, 5]:
        return reject('invalid_five_per_team_binding')
    names = defaultdict(set)
    for i in ids:
        names[name_key(by_id[i].get('teamName', ''))].add(team_by_id[i])
    clean = []
    for p in players:
        key = str(p['steamid']); m = p.get('approx_metrics') or {}
        if names.get(name_key(p.get('team_name', ''))) != {team_by_id[key]}:
            return reject('player_team_name_conflict')
        for k, ceiling in (('kills', 5*rounds), ('deaths', rounds), ('assists', 5*rounds),
                           ('headshot_kills', p.get('kills', 0)), ('damage_total', 500*rounds)):
            if type(p.get(k)) is not int or not 0 <= p[k] <= ceiling:
                return reject('invalid_player_boxscore')
        for k, lo, hi in (('rltv_rating_2_1', 0, 5), ('impact_rating', -5, 10),
                          ('kast_pct', 0, 100), ('opener_kills', 0, p['kills']),
                          ('opener_deaths', 0, p['deaths']), ('trades', 0, p['kills']),
                          ('traded_deaths', 0, p['deaths'])):
            if not finite(m.get(k), lo, hi):
                return reject('invalid_approx_boxscore')
        clean.append(dict(steamid=key, hltv_player_id=str(by_id[key]['hltvPlayerId']),
                          name=by_id[key].get('name') or p['name'], team=team_by_id[key],
                          rounds=rounds, rating_approx=float(m['rltv_rating_2_1']),
                          adr=p['damage_total']/rounds, kast_pct=float(m['kast_pct']),
                          opening_activity=(m['opener_kills']+m['opener_deaths'])/rounds,
                          opening_net=(m['opener_kills']-m['opener_deaths'])/rounds,
                          trade_rate=m['trades']/rounds, swing_approx=m.get('round_swing')))
    opening_kills = sum(p['approx_metrics']['opener_kills'] for p in players)
    opening_deaths = sum(p['approx_metrics']['opener_deaths'] for p in players)
    if opening_kills != opening_deaths or opening_kills > rounds:
        return reject('opening_totals_conflict')
    source_teams = source_map.get('teamStats', [])
    seen = set()
    for t in source_teams:
        binding = names.get(name_key(t.get('teamName', '')), set())
        if len(binding) != 1:
            return reject('ambiguous_team_aggregate')
        team = next(iter(binding))
        if team in seen:
            return reject('duplicate_team_aggregate')
        seen.add(team)
        ps = [p for p in players if team_by_id[str(p['steamid'])] == team]
        if sum(p['kills'] for p in ps) != t.get('kills') or sum(p['deaths'] for p in ps) != t.get('deaths'):
            return reject('team_kills_deaths_conflict')
        adr = sum(p['damage_total'] for p in ps)/(5*rounds)
        rating = sum(p['approx_metrics']['rltv_rating_2_1'] for p in ps)/5
        if not finite(t.get('adr'), 0, 500) or abs(adr-t['adr']) > .05:
            return reject('team_adr_conflict')
        if not finite(t.get('rltv'), 0, 5) or abs(rating-t['rltv']) > .015:
            return reject('team_approx_rating_conflict')
    if seen != set(scores):
        return reject('missing_team_aggregate')
    swing_reason = []
    for p in players:
        m = p['approx_metrics']
        if (not finite(m.get('round_swing'), -100, 100)
                or not finite(m.get('raw_round_wpa_total'), -100*rounds, 100*rounds)):
            swing_reason.append('nonfinite_or_out_of_range')
        elif abs(m['round_swing']-m['raw_round_wpa_total']/rounds) > .051:
            swing_reason.append('swing_round_denominator_conflict')
    if not swing_reason and abs(sum(p['approx_metrics']['raw_round_wpa_total'] for p in players)) > .6:
        swing_reason.append('swing_zero_sum_conflict')
    if swing_reason:
        for p in clean:
            p['swing_approx'] = None
    captured = [record.get('observed_available_at'), source_map.get('downloaded_at'), source_map.get('first_observed_at')]
    captured = [t for t in captured if t]
    if not captured:
        return reject('unknown_capture_timestamp')
    observation = {k: record.get(k) for k in ('id', 'series_id', 'team_a', 'team_b', 'start',
                   'ended_at', 'available_at', 'map_name')}
    observation.update(players=clean, metric_source='rlin-approx-v1', event_training_allowed=False,
                       captured_at=max(captured, key=instant), swing_passed=not swing_reason,
                       historical_availability_verified=False)
    return dict(passed=True, swing_passed=not swing_reason, swing_reasons=sorted(set(swing_reason)),
                reason=None, observation=observation)


def parse_vrs(text, nominal_date, captured_at, aliases):
    date = pd.Timestamp(nominal_date, tz='UTC')
    if 'Standings as of '+date.strftime('%Y_%m_%d') not in text:
        raise ValueError('VRS nominal date does not match its header')
    instant(captured_at)
    teams, ambiguous = {}, set()
    for line in text.splitlines():
        cells = [c.strip() for c in line.split('|')]
        if len(cells) < 7 or not cells[1].isdigit():
            continue
        rank, points, name = int(cells[1]), int(cells[2]), cells[3]
        roster = [p.strip() for p in cells[4].split(',')]
        if rank < 1 or points < 0 or any(not name_key(n) for n in roster) or len(set(map(name_key, roster))) != len(roster):
            raise ValueError('Invalid ranked roster')
        identities = aliases.get(name_key(name), set())
        if len(identities) != 1:
            continue
        team = next(iter(identities))
        if team in teams:
            ambiguous.add(team)
        teams[team] = dict(rank=rank, points=points, name=name, ranked_core=roster,
                           roster=roster if len(roster) == 5 else [], roster_complete=len(roster) == 5)
    for team in ambiguous:
        teams.pop(team)
    return dict(nominal_date=date.isoformat(), assumed_available_at=(date+pd.Timedelta(days=2)).isoformat(),
                captured_at=captured_at, historical_availability_verified=False, teams=teams)


class PlayerHistory:
    def __init__(self, observations, snapshots=(), historical=False):
        self.observations = list(observations)
        self.snapshots = list(snapshots)
        self.historical = historical

    def snapshot(self, at):
        key = 'assumed_available_at' if self.historical else 'captured_at'
        eligible = [s for s in self.snapshots if instant(s[key]) < at]
        return max(eligible, key=lambda s: instant(s['nominal_date'])) if eligible else None

    def focus(self, target):
        snapshot = self.snapshot(instant(target['start']))
        ranks = [snapshot['teams'].get(target['team_'+s], {}).get('rank') if snapshot else None for s in ('a', 'b')]
        if None in ranks:
            group = 'unknown'
        else:
            n = sum(r <= 60 for r in ranks)
            group = ('neither_target', 'cross_target', 'both_target')[n]
        return dict(rank_a=ranks[0], rank_b=ranks[1], slice=group)

    def features(self, target):
        at = instant(target['start']); pair = {target['team_a'], target['team_b']}
        prior = []
        for h in self.observations:
            if h['series_id'] == target['series_id'] or not h.get('ended_at') or not h.get('available_at'):
                continue
            if instant(h['ended_at']) >= at or instant(h['available_at']) >= at:
                continue
            if not self.historical and (not h.get('captured_at') or instant(h['captured_at']) >= at):
                continue
            if ({h['team_a'], h['team_b']} == pair
                    and abs((instant(h['start'])-instant(target.get('series_start', target['start']))).total_seconds()) <= 10800):
                continue
            prior.append(h)
        aliases, records = defaultdict(set), defaultdict(list)
        for h in prior:
            snap = self.snapshot(instant(h['start']))
            for p in h['players']:
                aliases[name_key(p['name'])].add(p['steamid'])
                opponent = h['team_b'] if p['team'] == h['team_a'] else h['team_a']
                points = snap['teams'].get(opponent, {}).get('points') if snap else None
                records[p['steamid']].append((h, p, points))
        result = {}
        snapshot = self.snapshot(at)
        for side in ('a', 'b'):
            team = target['team_'+side]
            team_maps = [h for h in prior if team in (h['team_a'], h['team_b'])]
            last = max(team_maps, key=lambda h: instant(h['start'])) if team_maps else None
            ranked = snapshot['teams'].get(team) if snapshot else None
            ids, source, lineup_at = [], 0, None
            if ranked and len(ranked['roster']) == 5 and (last is None or instant(snapshot['nominal_date']) > instant(last['start'])):
                ids = [next(iter(aliases[name_key(n)])) if len(aliases[name_key(n)]) == 1 else None for n in ranked['roster']]
                source, lineup_at = 2, instant(snapshot['nominal_date'])
            elif last:
                ids = [p['steamid'] for p in last['players'] if p['team'] == team]
                source, lineup_at = 1, instant(last['start'])
            known = [i for i in ids if i is not None]
            if len(set(known)) != len(known):
                raise ValueError('Duplicate player in inferred roster')
            profiles = [self.profile(records[i], at, target.get('map_name')) for i in known]
            covered = [p for p in profiles if p['rounds'] > 0]
            swing = [p for p in profiles if p['swing_rounds'] > 0]
            last_ids = {p['steamid'] for p in last['players'] if p['team'] == team} if last else None
            retained = len(set(known) & last_ids)/5 if last_ids is not None and len(known) == 5 else np.nan
            transfers = sum(max(records[i], key=lambda r: instant(r[0]['start']))[1]['team'] != team for i in known)
            values = dict(player_lineup_source=source, player_lineup_age=(at-lineup_at).total_seconds()/86400 if lineup_at else np.nan,
                          player_identity_known=len(known), player_covered=len(covered),
                          player_history_rounds=sum(p['rounds'] for p in profiles), player_history_maps=sum(p['maps'] for p in profiles),
                          player_retained=retained, player_transfers=transfers,
                          player_swing_covered=len(swing), player_swing_rounds=sum(p['swing_rounds'] for p in profiles))
            for field, getter in (('rating', 'rating_approx'), ('swing', 'swing_approx')):
                vals = [p[getter] for p in profiles if np.isfinite(p[getter])]
                values['player_'+field+'_mean'] = float(np.mean(vals)) if vals else np.nan
                values['player_'+field+'_max'] = max(vals) if vals else np.nan
                values['player_'+field+'_std'] = float(np.std(vals)) if vals else np.nan
            for name, field in (('adr_mean', 'adr'), ('kast_mean', 'kast_pct'), ('opening_activity', 'opening_activity'),
                                ('opening_net', 'opening_net'), ('trade_rate', 'trade_rate'), ('opponent_points', 'opponent_points'),
                                ('map_rating', 'map_rating'), ('map_swing', 'map_swing')):
                vals = [p[field] for p in profiles if np.isfinite(p[field])]
                values['player_'+name] = float(np.mean(vals)) if vals else np.nan
            result.update({k+'_'+side: v for k, v in values.items()})
        return result

    @staticmethod
    def profile(records, at, map_name):
        sums, counts = defaultdict(float), defaultdict(float)
        maps = 0
        priors = dict(rating_approx=1., adr=75., kast_pct=70., opening_activity=.2,
                      opening_net=0., trade_rate=.1, swing_approx=0., opponent_points=None,
                      map_rating=1., map_swing=0.)
        for h, p, points in records:
            age = (at-instant(h['start'])).total_seconds()/86400
            if not 0 <= age <= 180:
                continue
            weight = p['rounds']*exp(-age/90); maps += 1
            values = {k: p.get(k) for k in priors if k not in ('opponent_points', 'map_rating', 'map_swing')}
            values['opponent_points'] = points
            if map_name and h['map_name'] == map_name:
                values['map_rating'], values['map_swing'] = p['rating_approx'], p['swing_approx']
            for name, value in values.items():
                if value is not None and np.isfinite(value):
                    sums[name] += value*weight; counts[name] += weight
        output = {k: (sums[k]+20*prior)/(counts[k]+20) if counts[k] and prior is not None
                  else sums[k]/counts[k] if counts[k] else np.nan for k, prior in priors.items()}
        output.update(rounds=counts['rating_approx'], swing_rounds=counts['swing_approx'], maps=maps)
        return output

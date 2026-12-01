"""Two fixed probability adjustments for the November 20 offline study."""
from datetime import timedelta
from math import isfinite, log

from cs2_predictor.maps import instant
from scripts.live_map_score import score_state


def point_changes(team_a, team_b, start, snapshots):
    """Half-speed extrapolation of the last observed change in archived VRS points."""
    cutoff = instant(start)
    dated = {}
    for row in snapshots:
        nominal = instant(row['nominal_date'])
        available = instant(row['assumed_available_at'])
        if nominal <= cutoff and available < cutoff:
            if nominal not in dated or available > dated[nominal][0]:
                dated[nominal] = available, row['teams']
    if len(dated) < 2:
        return 0., 0.
    previous, current = sorted(dated)[-2:]
    factor = .5 * min(1., (cutoff-current) / (current-previous))
    changes = []
    for team in (team_a, team_b):
        values = [dated[date][1].get(team, {}).get('points') for date in (previous, current)]
        if any(value is None or not isfinite(value) for value in values):
            return 0., 0.
        changes.append(factor * (values[1]-values[0]))
    return tuple(changes)


def round_specialization(target, history):
    """Map-specific round odds relative to the same team's other map results."""
    cutoff = instant(target['start'])
    earliest = cutoff - timedelta(days=180)
    teams = (target['team_a'], target['team_b'])
    samples = {team: ([], []) for team in teams}
    for row in history:
        if (row.get('source_kind') != 'rlin_map' or row.get('qc_passed') is not True
                or row['series_id'] == target['series_id'] or not row.get('map_name')
                or not row.get('ended_at') or not row.get('available_at')
                or not earliest <= instant(row['ended_at']) < cutoff or instant(row['available_at']) >= cutoff):
            continue
        scores = row.get('round_score') or {}
        opponents = (row['team_a'], row['team_b'])
        if len(scores) != 2 or set(scores) != set(opponents):
            continue
        a, b = (scores[team] for team in opponents)
        try:
            winner = score_state(a, b)[3]
        except ValueError:
            continue
        if winner is None or winner != row['team_a_win']:
            continue
        group = int(row['map_name'] != target['map_name'])
        for team in opponents:
            if team in samples:
                samples[team][group].append(scores[team] / (a+b))

    counts = tuple(len(group) for team in teams for group in samples[team])
    if min(counts) == 0:
        return 0., counts
    effects = []
    for team in teams:
        same, other = samples[team]
        base = (1+sum(other)) / (2+len(other))
        rate = (10*base+sum(same)) / (10+len(same))
        effects.append(log(rate/(1-rate)) - log(base/(1-base)))
    return effects[0] - effects[1], counts

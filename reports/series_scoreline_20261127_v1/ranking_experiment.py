"""Isolate the effect of the ranking release and of updating it between releases."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.maps import name_key
from reports.series_scoreline_20261127_v1.run_experiment import (
    ARCHIVES, BUNDLE, EVIDENCE, HERE, REPORTS, ROOT, SNAPSHOTS, VRS, digest, load_history, paired_interval, read,
)
from scripts.confirmed_player_identity import confirmed_team_map
from scripts.player_strength_data import parse_vrs
from scripts.series_bo_models import majority_link
from scripts.series_scoreline import Decision, utc

OCTOBER = REPORTS/'official_roster_live_20261119_v1/valve/standings_global_2026_10_05.md'


@dataclass(frozen=True)
class Updated:
    p: float | None
    count_a: int
    count_b: int
    last: datetime | None


def probability(points, a, b, bo, theta):
    if a not in points or b not in points:
        return None
    z = np.array([theta * (points[a]-points[b])/400])
    return float(majority_link(z, np.array([bo]))[0][0])


def replay_release(initial, released, history, decisions, theta, key):
    """Store the expectation at kickoff; apply the innovation only on publication."""
    if not np.isfinite(theta) or theta < 0:
        raise ValueError('Invalid scale')
    points = dict(initial)
    counts, updated = Counter(), {}
    last = max(d.at for d in decisions)
    events = []
    for r in history:
        if released < r.start and r.available < last:
            a, b = key(r.team_a), key(r.team_b)
            if a != b and a in points and b in points:
                events.append((r.start, 0, r.match_id, r))
                events.append((r.available, 2, r.match_id, r))
    for d in decisions:
        if d.at <= released:
            raise ValueError('Ranking unavailable at the forecast cutoff')
        events.append((d.at, 1, d.match_id, d))
    pending, settled, forecasts = {}, set(), {}
    for at, kind, mid, item in sorted(events, key=lambda e: e[:3]):
        a, b = key(item.team_a), key(item.team_b)
        if kind == 0:
            pending[mid] = probability(points, a, b, item.best_of, theta)
        elif kind == 1:
            if mid in settled:
                raise ValueError('Own result already observed')
            latest = max((updated[t] for t in (a, b) if t in updated), default=None)
            forecasts[item] = Updated(probability(points, a, b, item.best_of, theta), counts[a], counts[b], latest)
        else:
            change = 24 * (int(item.wins_a > item.wins_b) - pending.pop(mid))
            points[a] += change
            points[b] -= change
            for team in (a, b):
                counts[team] += 1
                updated[team] = at
            settled.add(mid)
    return forecasts


def latest_release(snapshots, at):
    return max((s for s in snapshots if utc(s['assumed_available_at']) < at and utc(s['nominal_date']) <= at),
               key=lambda s: s['nominal_date'])


def metrics_and_differences(frame):
    scores, diffs = [], []
    for cohort, all_rows in frame.groupby('cohort'):
        subsets = [('all', all_rows)]
        if cohort == 'full':
            for key in ('fold', 'best_of'):
                subsets.extend((f'{key}_{n}', rows) for n, rows in all_rows.groupby(key))
            subsets.append(('october_release_available', all_rows[all_rows.used_october]))
        if cohort == 'pinnacle':
            subsets.append(('both_prices_within_15m', all_rows[all_rows.quote_age_minutes <= 15]))
            subsets.extend(all_rows.groupby(all_rows.start.str[:7]))
        for scope, rows in subsets:
            if rows.empty:
                continue
            dates = pd.to_datetime(rows.start, utc=True, format='ISO8601').dt.date
            info = dict(cohort=cohort, scope=scope, n=len(rows), dates=dates.nunique())
            models = ['incumbent', 'latest_release', 'updated_vrs']
            contrasts = [('latest_release', 'incumbent'), ('updated_vrs', 'latest_release'),
                         ('updated_vrs', 'incumbent')]
            if cohort != 'full':
                models += ['book', 'book_incumbent', 'book_updated']
                contrasts += [('updated_vrs', 'book'), ('book_updated', 'book'),
                              ('book_updated', 'book_incumbent')]
            losses = {}
            for model in models:
                p = rows[model].to_numpy()
                if not np.all((p > 0) & (p < 1)):
                    raise ValueError('Invalid probability')
                losses[model] = -np.log(np.where(rows.y == 1, p, 1-p))
                scores.append(dict(**info, model=model, log_loss=losses[model].mean(),
                                   brier=np.mean((p-rows.y)**2)))
            for candidate, ref in contrasts:
                delta = losses[candidate] - losses[ref]
                lo, hi = paired_interval(delta, dates)
                diffs.append(dict(**info, candidate=candidate, reference=ref,
                                  delta_ll=delta.mean(), low=lo, high=hi))
    return pd.DataFrame(scores), pd.DataFrame(diffs)


def run(out, first_run):
    if out.exists() or not out.is_relative_to(REPORTS):
        raise ValueError('Use a new output directory under reports')
    previous = first_run/'predictions.csv'
    frame = pd.read_csv(previous, float_precision='round_trip')
    inputs = read(first_run/'sha256.json')
    if any(digest(ROOT/path) != expected for path, expected in inputs.items()):
        raise ValueError('First experiment inputs changed')
    if frame.cohort.value_counts().to_dict() != {'full': 466, 'consensus': 52, 'pinnacle': 11}:
        raise ValueError('Cohorts have changed')
    snapshots = read(SNAPSHOTS)
    receipt_path = OCTOBER.with_suffix('.md.receipt.json')
    receipt = read(receipt_path)
    if digest(OCTOBER) != receipt['sha256']:
        raise ValueError('October source checksum mismatch')
    aliases = defaultdict(set)
    for s in snapshots:
        for team, row in s['teams'].items():
            aliases[name_key(row['name'])].add(team)
    october = parse_vrs(OCTOBER.read_text(encoding='utf-8'), '2026-10-05', receipt['observed_at'], aliases)
    enriched = [*snapshots, october]
    bindings = confirmed_team_map(read(BUNDLE)['teams'], read(EVIDENCE))
    def key(team):
        raw = f'pandascore:{team}'
        return bindings.get(raw, raw)

    history, _ = load_history()
    paths = [VRS/f'fold{n}_vrs_scale.joblib' for n in range(1, 5)]
    models = {i: joblib.load(p) for i, p in enumerate(paths, 1)}
    decisions = []
    grouped = defaultdict(set)
    selected_snapshots = {}
    for row in frame.itertuples():
        d = Decision(row.match_id, row.team_a, row.team_b, row.best_of, utc(row.cutoff))
        model = models[row.fold]
        if utc(model.cutoff_) >= d.at:
            raise ValueError('Post-cutoff model')
        old = latest_release(snapshots, d.at)
        first = {k: v['points'] for k, v in old['teams'].items()}
        p = probability(first, key(d.team_a), key(d.team_b), d.best_of, model.theta_)
        base = row.control if p is None else (p+row.control)/2
        np.testing.assert_allclose(base, row.incumbent, rtol=0., atol=1e-12)
        new = latest_release(enriched, d.at)
        group = (row.fold, new['nominal_date'])
        selected_snapshots[group] = new
        grouped[group].add(d)
        decisions.append((group, d))
    updated, latest = {}, {}
    for group, targets in grouped.items():
        snap = selected_snapshots[group]
        points = {k: v['points'] for k, v in snap['teams'].items()}
        theta = models[group[0]].theta_
        updated[group] = replay_release(points, utc(snap['assumed_available_at']), history, targets, theta, key)
        latest[group] = {d: probability(points, key(d.team_a), key(d.team_b), d.best_of, theta) for d in targets}
    evidence = []
    for (group, d), row in zip(decisions, frame.itertuples(), strict=True):
        u = updated[group][d]
        fresh = latest[group][d]
        p = row.control if u.p is None else (u.p+row.control)/2
        fresh_p = row.control if fresh is None else (fresh+row.control)/2
        used_october = group[1] == october['nominal_date']
        if not used_october:
            np.testing.assert_allclose(row.incumbent, fresh_p, rtol=0., atol=1e-12)
        evidence.append(dict(latest_release=fresh_p, updated_vrs=p, book_updated=(row.book+p)/2,
                             used_october=used_october, release_nominal=group[1],
                             release_assumed_at=selected_snapshots[group]['assumed_available_at'],
                             vrs_pair=fresh is not None, updates_a=u.count_a, updates_b=u.count_b,
                             last_team_update=u.last.isoformat() if u.last else None))
    frame = pd.concat([frame, pd.DataFrame(evidence)], axis=1)
    scores, diffs = metrics_and_differences(frame)
    audit = dict(frozen_rows_reproduced=len(frame), october_teams_resolved=len(october['teams']),
                 october_received=receipt['observed_at'], october_assumed_available=october['assumed_available_at'],
                 october_contemporaneous_bytes_verified=False, new_fits=0, coverage={})
    for cohort, rows in frame.groupby('cohort'):
        audit['coverage'][cohort] = dict(n=len(rows), ranked_pair=int(rows.vrs_pair.sum()),
            october_release_available=int(rows.used_october.sum()),
            release_changed=int((abs(rows.latest_release-rows.incumbent) > 1e-12).sum()),
            updated_known_pair=int((rows.vrs_pair & ((rows.updates_a+rows.updates_b) > 0)).sum()),
            updated_changed=int((abs(rows.updated_vrs-rows.latest_release) > 1e-12).sum()))
    files = [HERE/'ranking_protocol.md', Path(__file__), previous, first_run/'sha256.json',
             OCTOBER, receipt_path, SNAPSHOTS, BUNDLE, EVIDENCE, *ARCHIVES, *paths]
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/'run'
        stage.mkdir()
        for name, data in [('predictions', frame), ('metrics', scores), ('comparisons', diffs)]:
            data.to_csv(stage/(name+'.csv'), index=False, float_format='%.17g')
        for name, data in [('audit', audit), ('sha256', {p.relative_to(ROOT).as_posix(): digest(p) for p in files})]:
            (stage/(name+'.json')).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                                             encoding='utf-8')
        stage.rename(out)
    print(scores[scores.scope == 'all'].pivot(index='model', columns='cohort', values='log_loss').to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--first-run', type=Path, default=HERE/'run')
    args = parser.parse_args()
    run(args.output.resolve(), args.first_run.resolve())

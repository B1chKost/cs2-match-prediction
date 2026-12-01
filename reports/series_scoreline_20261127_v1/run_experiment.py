"""Replay the registered offline scoreline experiment into a new report directory."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import timedelta
import gzip
from hashlib import file_digest
from itertools import groupby, product
import json
from pathlib import Path
import platform
import re
import sqlite3
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from reports.oddspapi_cs2_20261118_v1.evaluate import pair
from scripts.baseline_research_models import apply_policy
from scripts.confirmed_player_identity import confirmed_team_map
from scripts.native_baseline_models import rich_replay
from scripts.series_scoreline import Decision, candidate_probability, parse_result, replay, select_parameters, utc
from scripts.vrs_strength_models import vrs_features

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
ROOT = REPORTS.parent
ARCHIVES = (REPORTS/'data_expansion_20261117_v1/pandascore_early.sqlite',
            REPORTS/'identity_matching_v1/final_run/pandascore.sqlite')
VRS = REPORTS/'player_vrs_corrected_20261117_v1/run'
ODDS = REPORTS/'oddspapi_cs2_20261118_v1'
DUAL = REPORTS/'dual_study_20261117_v1/frozen/inputs.json'
BUNDLE = REPORTS/'map_result_v1/unified/bundle.json'
EVIDENCE = REPORTS/'history_elo_v1/run/mapping_evidence.json'
SNAPSHOTS = REPORTS/'player_strength_20261117_v1/run/vrs_snapshots.json'
PAIRS = REPORTS/'market_expanded_20261117_v1/comparison/paired_predictions.csv'
INNER_START = utc('2026-04-01T00:00:00Z')
OUTER_START = utc('2026-06-12T19:36:16.664493Z')
STOP = utc('2026-10-12T19:36:16.664493Z')
GRID = tuple(product((.5, 1., 1.5), (30., 90., 180.)))
PROBABILITIES = ('neutral', 'binary', 'score', 'control', 'incumbent', 'candidate',
                 'book', 'book_incumbent', 'book_candidate')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    with path.open('rb') as src:
        return file_digest(src, 'sha256').hexdigest()


def resolve_versions(versions):
    def signature(r):
        return (r.start, r.end, r.best_of, tuple(sorted(((r.team_a, r.wins_a), (r.team_b, r.wins_b)))))

    counts = Counter()
    results = []
    for _, group in groupby(sorted(versions, key=lambda r: (r.match_id, r.available)), key=lambda r: r.match_id):
        first = None
        revised = False
        for _, releases in groupby(group, key=lambda r: r.available):
            simultaneous = list(releases)
            records = {signature(r) for r in simultaneous}
            if len(records) != 1:
                counts['ambiguous_release_times'] += 1
                continue
            if first is None:
                first = simultaneous[0]
                results.append(first)
            elif signature(first) not in records:
                revised = True
        counts['later_conflicting_matches'] += int(revised)
    return results, counts


def load_history():
    versions = []
    audit = {}
    for path in ARCHIVES:
        counts = Counter()
        # Restrict old test by the raw version's own end, without joining to later results.
        sql = """SELECT source_key, payload FROM raw_matches WHERE source_key LIKE 'pandascore:%'
                 AND json_extract(payload, '$.status') = 'finished'
                 AND julianday(json_extract(payload, '$.end_at')) < julianday(?)"""
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1', uri=True)) as db:
            for key, payload in db.execute(sql, (STOP.isoformat(),)):
                raw = json.loads(payload)
                if key != f"pandascore:{raw.get('id')}":
                    raise ValueError('Archive source key mismatch')
                try:
                    r = parse_result(raw)
                except ValueError as exc:
                    counts[str(exc)] += 1
                    continue
                if r.available >= STOP:
                    counts['released_after_study'] += 1
                    continue
                counts['validated_versions'] += 1
                versions.append(r)
        audit[path.name] = counts
    results, revisions = resolve_versions(versions)
    lags = [(r.available-r.end).total_seconds()/3600 for r in results]
    audit.update(unique_series=len(results), revisions=revisions, formats=Counter(r.best_of for r in results),
                 available_lag_hours=dict(zip(('median', 'p95', 'max'), np.quantile(lags, [.5, .95, 1]))))
    return results, audit


def provider_id(key):
    source, value = key.split(':')
    if source != 'pandascore' or not value.isdecimal():
        raise ValueError('Require a stable PandaScore ID')
    return int(value)


def decision(row, teams, at):
    return Decision(provider_id(row['source_key']), provider_id(teams[row['team_a']]['source_key']),
                    provider_id(teams[row['team_b']]['source_key']), row['best_of'], utc(at))


def frozen_samples(local, teams):
    refs = pd.read_csv(VRS/'predictions.csv', float_precision='round_trip')
    refs = refs[(refs.unit == 'series') & (refs.model == 'vrs_scale_half_old')]
    book = pd.read_csv(PAIRS, float_precision='round_trip').set_index('local_id', verify_integrity=True)
    if (refs.duplicated(['cohort', 'id']).any() or refs.cohort.value_counts().to_dict() != {'full': 466, 'market': 52}
            or set(book.index) != set(refs.loc[refs.cohort == 'market', 'id'])):
        raise ValueError('Frozen target IDs differ from registered cohorts')
    rows = []
    for p in refs.itertuples():
        src = local[p.id]
        d = decision(src, teams, p.start)
        y = int(src['winner'] == src['team_a'])
        if y != p.y or not OUTER_START <= d.at < STOP:
            raise ValueError('Wrong label, side or period for frozen target')
        row = dict(local_id=p.id, decision=d, fold=p.fold, y=y, cohort='full', start=src['start'],
                   incumbent=p.p, control=p.p_old)
        if p.cohort == 'market':
            q = book.loc[p.id]
            if (d.at != utc(q['asof']) or d.at+timedelta(minutes=30) != utc(q.start)
                    or not utc(q.model_fit_cutoff) < d.at or utc(q.captured_at) > d.at
                    or (q.team_a, q.team_b, q.best_of, q.y, q.model_fold) !=
                       (src['team_a'], src['team_b'], d.best_of, y, p.fold)
                    or not np.allclose([q.p_market, q.p_model], [p.p_market, p.p_old], rtol=0., atol=1e-12)):
                raise ValueError('Consensus identity, timing or probability mismatch')
            row.update(cohort='consensus', start=q.start, book=q.p_market, quote_id=q.provider_id,
                       changed_a=q.captured_at, changed_b=q.captured_at, quote_age_minutes=q.capture_age_minutes,
                       input_oldest_at=q.input_oldest_at, book_count=q.book_count)
        elif d.at != utc(src['start']):
            raise ValueError('Frozen full prediction start differs')
        rows.append(row)
    return rows


def norm_name(name):
    return re.sub('[^a-z0-9]', '', name.casefold())


def named_quote(target, markets, name_a, name_b, local_start):
    names = tuple(map(norm_name, (name_a, name_b)))
    listed = tuple(map(norm_name, (target['a'], target['b'])))
    if len(set(names)) != 2 or set(names) != set(listed):
        raise ValueError('team_orientation_unverified')
    at = min(utc(target['start']), utc(target['provider_start']), utc(local_start)) - timedelta(minutes=30)
    quote = pair(markets, 171, pd.Timestamp(at))
    if quote is None:
        return None
    reverse = (names != listed) != target['reverse']
    ka, kb = (quote['odds2'], quote['odds1']) if reverse else (quote['odds1'], quote['odds2'])
    ta, tb = (quote['changed2'], quote['changed1']) if reverse else (quote['changed1'], quote['changed2'])
    return dict(at=at, book=kb/(ka+kb), odds_a=ka, odds_b=kb, changed_a=ta, changed_b=tb,
                quote_age_minutes=quote['age_minutes'])


def named_samples(inputs, bundle, teams, local, results):
    links = defaultdict(set)
    for link in bundle['links']:
        if link['status'] == 'matched':
            links['rlin:'+str(link['rlin_id'])].add(link['pandascore_id'])
    by_key = {r['source_key']: r for r in local.values()}
    verified = {r.match_id: r for r in results}
    rows, excluded, sources = [], [], []
    for t in read(ODDS/'targets.json'):
        mid = t['id']
        path = ODDS/('historical-odds_'+t.get('fixture', '')+'.json.gz')
        if not path.is_file():
            excluded.append(dict(target=mid, reason='archive_unavailable'))
            continue
        sources.append(path)
        if t['cohort'] == 'series':
            src = local[int(mid)]
        elif len(links[mid]) == 1 and next(iter(links[mid])) in by_key:
            src = by_key[next(iter(links[mid]))]
        else:
            excluded.append(dict(target=mid, reason='no_unique_verified_series_link'))
            continue
        with gzip.open(path, 'rt', encoding='utf-8-sig') as stream:
            h = json.load(stream)
        if h['fixtureId'] != t['fixture']:
            raise ValueError('Wrong bookmaker archive')
        try:
            quote = named_quote(t, h['bookmakers'].get('pinnacle', {}).get('markets', {}),
                                teams[src['team_a']]['name'], teams[src['team_b']]['name'], src['start'])
        except ValueError as exc:
            if str(exc) != 'team_orientation_unverified':
                raise
            excluded.append(dict(target=mid, reason=str(exc)))
            continue
        if quote is None:
            excluded.append(dict(target=mid, reason='no_active_two_sided_series_quote'))
            continue
        d = decision(src, teams, quote.pop('at'))
        y = int(src['winner'] == src['team_a'])
        result = verified.get(d.match_id)
        if result is None:
            excluded.append(dict(target=mid, reason='no_verified_played_scoreline'))
            continue
        map_winner = result.team_a if result.wins_a > result.wins_b else result.team_b
        if ({result.team_a, result.team_b} != {d.team_a, d.team_b} or result.best_of != d.best_of
                or int(map_winner == d.team_a) != y or not d.at < result.start):
            raise ValueError('Named quote settlement differs from archived series')
        rows.append(dict(local_id=src['id'], decision=d, cohort='pinnacle', y=y, target=mid,
                         quote_id=t['fixture'], start=(d.at+timedelta(minutes=30)).isoformat(), **quote))
    if len(rows)+len(excluded) != 16 or len({r['local_id'] for r in rows}) != len(rows):
        raise ValueError('Unexpected named sample denominator')
    return rows, excluded, sources


def replay_frozen(rows, inputs, bundle, local, teams):
    """Use dated weights and reconstruct features on each common quote cutoff."""
    last = max(row['decision'].at for row in rows)
    probes = []
    for i, row in enumerate(rows):
        d = row['decision']
        src = local[row['local_id']]
        probes.append(dict(id=-90_000_000-i, team_a=src['team_a'], team_b=src['team_b'],
                           winner=src['team_a'], best_of=d.best_of, start=d.at.isoformat(),
                           end='2099-01-01T00:00:00Z'))
    def features(history):
        past = [r for r in [*history, *inputs['local']] if utc(r['end']) < last]
        return rich_replay([*past, *probes]).set_index('id', verify_integrity=True)

    cb_features = features(inputs['cb_early'])
    bo_features = features(inputs['early'])
    canonical = confirmed_team_map(bundle['teams'], read(EVIDENCE))
    snapshots = read(SNAPSHOTS)
    sources = []
    models = []
    for fold in range(1, 5):
        paths = [REPORTS/f'rlin_real_training_20261117_v1/run/fold{fold}_rlin202_true_end_history.joblib',
                 REPORTS/f'series_bo_followup_20261117_v1/run/fold{fold}_BT_majority_link.joblib',
                 VRS/f'fold{fold}_vrs_scale.joblib']
        cb, bo, vrs = map(joblib.load, paths)
        cutoff = max(utc(m.cutoff_) for m in (cb, bo, vrs))
        models.append((cutoff, fold, cb, bo, vrs))
        sources.extend(paths)
    for row, probe in zip(rows, probes, strict=True):
        d = row['decision']
        cutoff, fold, cb, bo, vrs = max(m for m in models if m[0] < d.at)
        idx = [probe['id']]
        b = bo_features.loc[idx].assign(team_a=probe['team_a'], team_b=probe['team_b'])
        old = (cb.predict(cb_features.loc[idx]) + apply_policy(bo.predict(b), b, 'smooth'))/2
        ids = [teams[probe[k]]['source_key'] for k in ('team_a', 'team_b')]
        a, b = (canonical.get(k, k) for k in ids)
        x = vrs_features(dict(start=d.at.isoformat(), team_a=a, team_b=b), snapshots, historical=True)
        scalar = vrs.predict(pd.DataFrame([dict(x, best_of=d.best_of)]), old)
        row.update(fold=fold, incumbent=float((scalar[0]+old[0])/2), control=float(old[0]),
                   fitted_before=cutoff.isoformat())
    return sources


def materialize(samples, ratings, teams, local):
    rows = []
    for sample in samples:
        d = sample['decision']
        f = ratings[d]
        r = {k: v for k, v in sample.items() if k != 'decision'}
        candidate = candidate_probability(r['incumbent'], r['control'], f)
        src = local[r['local_id']]
        r.update(match_id=d.match_id, cutoff=d.at.isoformat(), best_of=d.best_of, team_a=d.team_a,
                 team_b=d.team_b, name_a=teams[src['team_a']]['name'], name_b=teams[src['team_b']]['name'],
                 neutral=.5, binary=f.winner, score=f.score, support=f.support, candidate=candidate,
                 latest_update=f.latest.isoformat() if f.latest else None)
        if 'book' in r:
            r.update(book_candidate=(r['book']+candidate)/2, book_incumbent=(r['book']+r['incumbent'])/2)
        if any(not 0 < r[c] < 1 for c in PROBABILITIES if c in r):
            raise ValueError('Nonfinite or out-of-range probability')
        rows.append(r)
    return pd.DataFrame(rows).sort_values(['cohort', 'cutoff', 'match_id'])


def paired_interval(diff, dates):
    days = pd.DataFrame({'date': dates, 'delta': diff}).groupby('date').delta.agg(['sum', 'size'])
    n = len(days)
    if n < 5:
        return None, None
    draws = np.random.default_rng(42).integers(0, n, size=(5000, n))
    means = days['sum'].to_numpy()[draws].sum(axis=1)/days['size'].to_numpy()[draws].sum(axis=1)
    return tuple(np.quantile(means, [.025, .975]))


def summarize(frame):
    metrics, comparisons = [], []
    def summarize_slice(cohort, label, group):
        if group.empty:
            return
        dates = pd.to_datetime(group.start, utc=True, format='ISO8601').dt.date
        y = group.y.to_numpy()
        base = dict(cohort=cohort, scope=label, n=len(y), dates=dates.nunique())
        losses = {}
        for model in PROBABILITIES:
            if model.startswith('book') and cohort == 'full':
                continue
            p = group[model].to_numpy()
            loss = -np.log(np.where(y == 1, p, 1-p))
            losses[model] = loss
            metrics.append(dict(**base, model=model, log_loss=loss.mean(), brier=np.mean((p-y)**2)))
        contrasts = [('candidate', 'incumbent'), ('score', 'binary'), ('score', 'incumbent')]
        if cohort != 'full':
            contrasts += [('incumbent', 'book'), ('candidate', 'book'), ('score', 'book'),
                          ('book_candidate', 'book'), ('book_candidate', 'book_incumbent')]
        for candidate, reference in contrasts:
            delta = losses[candidate] - losses[reference]
            lo, hi = paired_interval(delta, dates)
            comparisons.append(dict(**base, candidate=candidate, reference=reference,
                                    delta_ll=delta.mean(), low=lo, high=hi))

    for cohort, group in frame.groupby('cohort'):
        summarize_slice(cohort, 'all', group)
        if cohort == 'full':
            for key in ('fold', 'best_of'):
                for value, part in group.groupby(key):
                    summarize_slice(cohort, f'{key}_{value}', part)
        if cohort == 'pinnacle':
            summarize_slice(cohort, 'both_prices_within_15m', group[group.quote_age_minutes <= 15])
            for month, part in group.groupby(group.start.str[:7]):
                summarize_slice(cohort, month, part)
    return pd.DataFrame(metrics), pd.DataFrame(comparisons)


def run(out):
    if not out.is_relative_to(REPORTS) or out.exists():
        raise ValueError('Use a new directory under reports')
    history, audit = load_history()
    inputs = read(DUAL)
    local = {r['id']: r for r in inputs['local'] if utc(r['end']) < STOP}
    teams = {t['id']: t for t in inputs['teams']}
    ids = {provider_id(r['source_key']) for r in [*inputs['early'], *local.values()]
           if r['tier'] in ('S', 'A', 'B') and INNER_START <= utc(r['start']) < OUTER_START}
    selected, grid = select_parameters(history, ids, INNER_START, OUTER_START, GRID)
    print('Shared parameters selected on early dates:', selected, 'series:', grid[0]['n'], flush=True)

    samples = frozen_samples(local, teams)
    bundle = read(BUNDLE)
    named, excluded, archives = named_samples(inputs, bundle, teams, local, history)
    if not named:
        raise ValueError('No verified named bookmaker pairs')
    models = replay_frozen(named, inputs, bundle, local, teams)
    consensus = {r['decision']: r for r in samples if r['cohort'] == 'consensus'}
    overlap = [r for r in named if r['decision'] in consensus]
    if not overlap:
        raise ValueError('No common timestamp for reference replay')
    for r in overlap:
        for col in ('incumbent', 'control'):
            np.testing.assert_allclose(r[col], consensus[r['decision']][col], rtol=0., atol=1e-12)
    samples.extend(named)
    forecasts = replay(history, [r['decision'] for r in samples], *selected)
    frame = materialize(samples, forecasts, teams, local)
    metrics, comparisons = summarize(frame)
    audit.update(inner_candidates=len(ids), inner_scored=grid[0]['n'], selected_sigma=selected[0],
                 selected_half_life_days=selected[1], named_targets=16, named_pairs=len(named),
                 named_exclusions=excluded, same_clock_reference_reproduced=[r['local_id'] for r in overlap],
                 development_only=True, market_used_for_selection=False,
                 runtime=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__))
    files = [HERE/'protocol.md', Path(__file__), ROOT/'scripts/series_scoreline.py',
             ROOT/'scripts/series_bo_models.py', ROOT/'scripts/vrs_strength_models.py',
             ROOT/'scripts/native_baseline_models.py', ROOT/'scripts/baseline_research_models.py',
             ROOT/'scripts/confirmed_player_identity.py', ODDS/'evaluate.py',
             *ARCHIVES, DUAL, BUNDLE, EVIDENCE, SNAPSHOTS, PAIRS, VRS/'predictions.csv',
             ODDS/'targets.json', *archives, *models]
    hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in files}
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/'run'
        stage.mkdir()
        for name, data in [('predictions', frame), ('metrics', metrics), ('comparisons', comparisons),
                           ('inner_selection', pd.DataFrame(grid))]:
            data.to_csv(stage/(name+'.csv'), index=False, float_format='%.17g')
        for name, data in [('audit', audit), ('sha256', hashes)]:
            (stage/(name+'.json')).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                                             encoding='utf-8')
        stage.rename(out)
    print(metrics[metrics.scope == 'all'].pivot(index='model', columns='cohort', values='log_loss').to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output.resolve())

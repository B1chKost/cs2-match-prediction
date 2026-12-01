"""Separate real-data backfill contrast; never imported by production."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import re
import sqlite3

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.experiment_stats import paired_block_intervals, score_summary
from cs2_predictor.map_data import HISTORY_ID_REPAIRS
from scripts.baseline_research_models import FitBudget, temporal_split, apply_policy, elo_prior
from scripts.native_baseline_models import NativeCatBoost, rich_replay, swap_rich
from scripts.run_baseline_research import ROOT, sha, write, scalar_metrics
from scripts.team_strength_models import TeamStrengthModel

BASE = ROOT / 'reports/baseline_research_20261117_v1/run'
OUT = ROOT / 'reports/rlin_real_training_20261117_v1'
CAPTURE = ROOT / 'reports/data_expansion_20261117_v1'


def external_number(key):
    if not isinstance(key, str) or not re.fullmatch(r'pandascore:\d+', key):
        raise ValueError('Invalid external ID')
    return int(key.split(':')[1])


def normalize_early(rows, production_teams, existing):
    seen, overlap = set(), {r['source_key'] for r in existing}
    accepted, rejected = [], []
    for r in rows:
        key = r['source_key']
        if key in seen:
            raise ValueError('duplicate early source ID')
        if key in overlap:
            raise ValueError('overlap with frozen source')
        seen.add(key)
        start, end = pd.Timestamp(r['start']), pd.Timestamp(r['end'])
        if (r['status'] != 'finished' or pd.isna(start) or pd.isna(end)
                or start.tzinfo is None or end.tzinfo is None or end <= start
                or r['winner_key'] not in (r['a_key'], r['b_key'])
                or r['a_key'] == r['b_key'] or r['best_of'] not in (1, 3, 5)):
            rejected.append(dict(source_key=key, reason='invalid_result_or_completion'))
            continue
        a, b = (production_teams.get(r[k], -external_number(r[k])) for k in ('a_key', 'b_key'))
        accepted.append(dict(id=-external_number(key), source_key=key, team_a=a, team_b=b,
            winner=a if r['winner_key'] == r['a_key'] else b, start=start.isoformat(), end=end.isoformat(),
            best_of=r['best_of'], status='finished', tier=r['tier'], a_key=r['a_key'], b_key=r['b_key'],
            a_name=r['a_name'], b_name=r['b_name'], historical_availability_verified=False))
    return dict(rows=accepted, rejected=rejected)


def qualify_rlin(catalogs, rows, aliases=None):
    norm = lambda v: re.sub(r'[^a-z0-9]', '', str(v).casefold())
    names, pairs = defaultdict(set), defaultdict(list)
    for r in rows:
        for side in ('a', 'b'):
            key = r[side + '_key']
            for name in [r[side + '_name'], *(aliases or {}).get(key, [])]:
                names[norm(name)].add(key)
        pairs[frozenset((r['a_key'], r['b_key']))].append(r)
    seen, accepted, links, rejected = set(), {}, [], []
    lower, upper = pd.Timestamp('2026-01-01T00:00Z'), pd.Timestamp('2026-05-12T19:36:16.664493Z')
    for c in catalogs:
        for s in c['series']:
            if s['id'] in seen or not s.get('matchTime') or not lower.timestamp() <= s['matchTime'] < upper.timestamp():
                continue
            seen.add(s['id'])
            a, b = norm(s.get('team1')), norm(s.get('team2'))
            winner, bo = norm(s.get('winner')), s.get('bestOf')
            scores = [s.get('score1'), s.get('score2')]
            reason = None
            if (bo not in (1, 3, 5) or any(type(v) is not int or v < 0 for v in scores)
                    or max(scores) != (bo + 1) // 2 or scores[0] == scores[1]):
                reason = 'invalid_series_score'
            elif (winner != (a if scores[0] > scores[1] else b)
                  or [sum(norm(m.get('winner')) == name for m in s.get('maps', [])) for name in (a, b)] != scores
                  or len(s.get('maps', [])) != sum(scores)):
                reason = 'series_map_named_winner_conflict'
            elif len(names[a]) != 1 or len(names[b]) != 1 or names[a] == names[b]:
                reason = 'unconfirmed_team_mapping'
            else:
                ak, bk = next(iter(names[a])), next(iter(names[b]))
                candidates = [r for r in pairs[frozenset((ak, bk))] if r['best_of'] == bo
                              and abs(pd.Timestamp(r['start']).timestamp() - s['matchTime']) <= 10800]
                if len(candidates) != 1:
                    reason = 'ambiguous_or_missing_match'
                else:
                    r = candidates[0]
                    winning_key = r['a_key'] if r['winner'] == r['team_a'] else r['b_key']
                    if winning_key != (ak if winner == a else bk):
                        reason = 'pandascore_winner_conflict'
                    else:
                        accepted[r['source_key']] = r
                        links.append(dict(rlin_id=s['id'], pandascore=r['source_key'], end=r['end'],
                                          start_delta_seconds=pd.Timestamp(r['start']).timestamp() - s['matchTime']))
            if reason:
                rejected.append(dict(rlin_id=s['id'], reason=reason))
    duplicates = {k for k, n in Counter(link['pandascore'] for link in links).items() if n > 1}
    if duplicates:
        for link in links:
            if link['pandascore'] in duplicates:
                rejected.append(dict(rlin_id=link['rlin_id'], reason='non_unique_cross_source_match'))
        links = [link for link in links if link['pandascore'] not in duplicates]
        accepted = {k: v for k, v in accepted.items() if k not in duplicates}
    return dict(rows=list(accepted.values()), links=links, rejected=rejected)


def readonly(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA query_only=ON')
    return db


def load_sources():
    frozen = json.loads((BASE / 'local_source_snapshot.json').read_text())
    with readonly(ROOT / 'data/cs2.db') as db:
        teams = {r['source_key']: r['id'] for r in db.execute('SELECT id,source_key FROM teams')}
    with readonly(CAPTURE / 'pandascore_early.sqlite') as db:
        rows = [dict(r) for r in db.execute('''SELECT m.*,t.tier,a.source_key a_key,b.source_key b_key,
            w.source_key winner_key,a.name a_name,b.name b_name FROM matches m
            LEFT JOIN tournaments t ON t.id=m.tournament_id JOIN teams a ON a.id=m.team_a
            JOIN teams b ON b.id=m.team_b LEFT JOIN teams w ON w.id=m.winner''')]
    manifest = json.loads((CAPTURE / 'capture_manifest.json').read_text())
    assert manifest['complete'] and len(rows) == manifest['rows']
    for page in manifest['pages']:
        assert sha(CAPTURE / page['file']) == page['sha256']
    normalized = normalize_early(rows, teams, frozen)
    early = normalized['rows']
    assert len(early) == 6325 and len(normalized['rejected']) == 11
    assert all(pd.Timestamp(r['start']) < pd.Timestamp('2026-05-12T19:36:16.664493Z') for r in early)
    catalogs = json.loads((ROOT / 'reports/rlin_archive_v1/catalog/catalogs.json').read_text())
    aliases = {key: [v[0], v[1]] for key, v in HISTORY_ID_REPAIRS.items()}
    qualified = qualify_rlin(catalogs, early, aliases)
    old_links = json.loads((CAPTURE / 'data_audit.json').read_text())['rlin_prior_warmup']['agreeing']
    old_ids = {r['pandascore'] for r in old_links}
    subset = [r for r in early if r['source_key'] in old_ids]
    assert len(subset) == 202
    return frozen, early, subset, qualified, normalized['rejected']


def run(output):
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT / 'reports'):
        raise ValueError('Use isolated reports output')
    output.mkdir(parents=True, exist_ok=False)
    protected = [ROOT / 'data/cs2.db', *sorted((ROOT / 'artifacts').rglob('*.joblib')),
        *sorted((ROOT / 'cs2_predictor').glob('*.py')), BASE / 'validation_predictions.csv',
        CAPTURE / 'pandascore_early.sqlite', Path(__file__), OUT / 'protocol.json']
    before = {str(p): sha(p) for p in protected}
    write(output / 'protected_before.json', before)
    protocol = json.loads((OUT / 'protocol.json').read_text())
    write(output / 'protocol.json', protocol)
    frozen, early, subset, qualified, rejected = load_sources()
    write(output / 'source_audit.json', dict(early=early, rejected=rejected, qualified_rlin=qualified,
                                            old_rlin_subset=len(subset), provenance='retrospective API capture'))
    histories = dict(local25=[], rlin202_true_end_history=subset, panda_history=early,
                     panda_labels=early, rlin_qualified_history=qualified['rows'])
    frames = {}
    for name, additional in histories.items():
        if name == 'panda_labels':
            frames[name] = frames['panda_history']
            continue
        records = [*additional, *frozen]
        assert len({r['source_key'] for r in records}) == len(records)
        assert len({r['id'] for r in records}) == len(records)
        frame = rich_replay(records).merge(pd.DataFrame(records)[['id', 'team_a', 'team_b', 'tier']], on='id', validate='one_to_one')
        frames[name] = frame
        frame.to_csv(output / (name + '_dataset.csv'), index=False, float_format='%.17g')
    print(f'Prepared real histories: early={len(early)}, qualified rlin={len(qualified["rows"])}, rejected rlin={dict(Counter(r["reason"] for r in qualified["rejected"]))}', flush=True)
    local_ids = {r['id'] for r in frozen}
    old = pd.read_csv(BASE / 'validation_predictions.csv', float_precision='round_trip')
    old_elo = old[(old.regime == 'frozen_SAB') & (old.model == 'elo')].set_index('id')
    old_bt = pd.read_csv(BASE.parent / 'team_strength/predictions.csv', float_precision='round_trip')
    old_bt = old_bt[(old_bt.regime == 'SAB') & (old_bt.model == 'bt_C1/smooth')].set_index('id')
    previous = pd.read_csv(ROOT / 'reports/baseline_next_20261117_v1/run/predictions.csv', float_precision='round_trip')
    reference = previous[previous.model == 'old_blend'].set_index('id')
    warm = previous[previous.model == 'rich_warm25/half_oldBT'].set_index('id')
    # Frozen control predictions from the previous identification-only run.
    control_path = ROOT / 'reports/baseline_next_20261117_v1/data_controls/predictions.csv'
    controls = pd.read_csv(control_path, float_precision='round_trip') if control_path.exists() else None
    boundaries = json.loads((BASE / 'protocol.json').read_text())['fold_boundaries']
    ledger = FitBudget(output / 'fit_ledger', 24)
    predictions, checks, fold_metrics = [], [], []
    target_ids = set(reference.index)
    for fold, (start, end) in enumerate(zip(boundaries, boundaries[1:]), 1):
        train_all, val_all = temporal_split(frames['panda_history'], start, end)
        val_all = val_all[val_all.id.isin(target_ids)]
        ids = val_all.id.to_numpy()
        np.testing.assert_array_equal(val_all.y, reference.loc[ids].y)
        bt_train = train_all[train_all.tier.isin(['S', 'A', 'B'])]
        ledger.claim(f'bt_{fold}')
        bt = TeamStrengthModel().fit(bt_train, start)
        joblib.dump(bt, output / f'fold{fold}_bt.joblib')
        B = old_bt.loc[ids].p.to_numpy()
        newB = apply_policy(bt.predict(val_all), val_all, 'smooth')
        forecasts = dict(old_elo=old_elo.loc[ids].p.to_numpy(), old_blend=reference.loc[ids].p.to_numpy(),
                         old_rlin_proxy_blend=warm.loc[ids].p.to_numpy(), new_BT=newB)
        for name in protocol['candidates']:
            train, val = temporal_split(frames[name], start, end)
            val = val.set_index('id').loc[ids].reset_index()
            if name != 'panda_labels':
                train = train[train.id.isin(local_ids)]
            assert (pd.to_datetime(train.end, utc=True, format='ISO8601') < pd.Timestamp(start)).all()
            assert not set(train.id) & set(ids)
            spec = dict(name=name, features='rich', depth=2, low_weight=.25)
            ledger.claim(f'cb_{fold}_{name}')
            model = NativeCatBoost(spec).fit(train, start)
            p = model.predict(val)
            path = output / f'fold{fold}_{name}.joblib'
            joblib.dump(model, path)
            np.testing.assert_array_equal(p, joblib.load(path).predict(val))
            deviations = []
            for bo in (1, 3, 5, np.nan):
                probe = val.assign(best_of=bo)
                deviations.append(float(np.abs(model.predict(probe) + model.predict(swap_rich(probe)) - 1).max()))
            assert max(deviations) < 1e-12
            if name == 'local25' and controls is not None:
                group = controls[controls.model == 'rich_low25/raw'].set_index('id')
                if len(group):
                    np.testing.assert_allclose(p, group.loc[ids].p, atol=2e-15, rtol=0)
            checks.append(dict(fold=fold, model=name, train_rows=len(train), weight_sum=model.weight_sum_,
                cutoff=start, swap_max=max(deviations), reload_exact=True, train_ids=train.id.tolist(), val_ids=ids.tolist()))
            forecasts[name + '/raw'] = p
            forecasts[name + '/half_oldBT'] = (p + B) / 2
            forecasts[name + '/half_newBT'] = (p + newB) / 2
            forecasts[name + '/history_Elo'] = elo_prior(val)
        for name, p in forecasts.items():
            fold_metrics.append(dict(fold=fold, model=name, **scalar_metrics(val_all.y, p)))
            predictions.extend(dict(fold=fold, id=int(i), start=s, y=int(y), model=name, p=float(prob))
                               for i, s, y, prob in zip(ids, val_all.start, val_all.y, p))
        pd.DataFrame(fold_metrics).to_csv(output / 'fold_metrics.csv', index=False)
        print(f'Fold {fold}: completed all 5 CB and 1 BT fits; targets={len(ids)}', flush=True)
    predictions = pd.DataFrame(predictions)
    predictions.to_csv(output / 'predictions.csv', index=False, float_format='%.17g')
    pooled, calibration, intervals = [], {}, {}
    for name, g in predictions.groupby('model', sort=False):
        pooled.append(dict(model=name, **scalar_metrics(g.y, g.p)))
        calibration[name] = score_summary(g.y, g.p)
        if '/half_oldBT' in name or '/half_newBT' in name or name == 'new_BT':
            intervals[name] = {ref_name: paired_block_intervals(g.y, g.p, ref.loc[g.id].p, g.start.str[:10], repeats=2000, seed=42)
                               for ref_name, ref in [('old_blend', reference), ('old_rlin_proxy_blend', warm)]}
    pd.DataFrame(pooled).to_csv(output / 'pooled_metrics.csv', index=False)
    write(output / 'calibration.json', calibration)
    write(output / 'paired_intervals.json', intervals)
    write(output / 'domain_checks.json', checks)
    assert all(sha(p) == h for p, h in before.items())
    write(output / 'completion.json', dict(status='complete', classifier_fits=24, production_unchanged=True,
        old_test_evaluated=False, publishable=False, targets=len(target_ids), data_end_assumption='available_after_source_reported_end'))
    print(pd.DataFrame(pooled).sort_values('log_loss').to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)

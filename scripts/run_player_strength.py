"""Locked aggregate player experiment: 12 series + 4 map fits, no promotion."""
import argparse
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.maps import instant, name_key
from cs2_predictor.experiment_stats import paired_block_intervals
from scripts.baseline_research_models import FitBudget, apply_policy
from scripts.native_baseline_models import swap_rich
from scripts.map_native_models import swap_maps
from scripts.player_strength_data import SCHEMA, PlayerHistory, parse_vrs
from scripts.player_strength_models import PlayerCatBoost, PlayerMapCatBoost
from scripts.run_baseline_research import ROOT, sha, scalar_metrics
from scripts.run_map_native_missing import read, write

STUDY = ROOT/'reports/player_strength_20261117_v1'
BASE = ROOT/'reports/rlin_real_training_20261117_v1/run'
SERIES = ROOT/'reports/series_bo_followup_20261117_v1/run'
MAPS = ROOT/'reports/map_early_labels_20261117_v1/run'
PROFILE = ROOT/'reports/model_market_transfer_20261117_v1/profile_run'


def source_context():
    bundle = read(ROOT/'reports/map_result_v1/unified/bundle.json')
    teams = read(ROOT/'reports/dual_study_20261117_v1/frozen/inputs.json')['teams']
    keys = {r['id']: r['source_key'] for r in teams}
    canonical = {k: r['canonical'] for k, r in bundle['teams'].items() if r.get('canonical') and not r.get('conflict')}
    def identity(team):
        key = keys.get(int(team), 'pandascore:'+str(-int(team)))
        return canonical.get(key, key)
    aliases = defaultdict(set)
    for t in teams:
        aliases[name_key(t['name'])].add(identity(t['id']))
    for key, item in bundle['teams'].items():
        if key not in canonical:
            continue
        for evidence in item.get('evidence', []):
            if evidence.get('name'):
                aliases[name_key(evidence['name'])].add(canonical[key])
    for h in read(MAPS/'history.json'):
        if h.get('source_kind') == 'rlin_map':
            for side in ('a', 'b'):
                if h.get('team_'+side+'_name'):
                    aliases[name_key(h['team_'+side+'_name'])].add(h['team_'+side])
    captures = read(STUDY/'probe/valve_capture.json')
    snapshots = []
    for c in captures:
        if c['status'] != 200:
            continue
        date = c['url'].split('standings_global_')[1][:10]
        path = STUDY/'probe'/('vrs_'+date+'.md')
        assert sha(path) == c['sha256']
        snapshots.append(parse_vrs(path.read_text(encoding='utf-8'), date.replace('_', '-'), c['captured_at'], aliases))
    observations = read(STUDY/'player_observations.json')
    history = PlayerHistory(observations, snapshots, historical=True)
    source_audit = read(BASE/'source_audit.json')
    local = read(ROOT/'reports/baseline_research_20261117_v1/run/local_source_snapshot.json')
    sources = {r['id']: r['source_key'] for r in [*source_audit['early'], *local]}
    parents = {r['pandascore_id']: 'rlin:'+str(r['rlin_id']) for r in bundle['links'] if r['status'] == 'matched'}
    for r in source_audit['qualified_rlin']['links']:
        value = 'rlin:'+str(r['rlin_id']); key = r['pandascore']
        if key in parents and parents[key] != value:
            raise ValueError('Conflicting parent identity')
        parents[key] = value
    return history, identity, sources, parents


def target_from_row(r, identity, sources, parents, series_start=None):
    key = sources[int(r['id'])]
    return dict(series_id=parents.get(key, key), start=r['start'], series_start=series_start or r['start'],
                team_a=identity(r['team_a']), team_b=identity(r['team_b']))


def prepare(output):
    history, identity, sources, parents = source_context()
    write(output/'vrs_snapshots.json', history.snapshots)
    def enrich(frame, starts=None):
        values = []
        for i, r in enumerate(frame.to_dict('records')):
            target = target_from_row(r, identity, sources, parents, starts.get(r['id']) if starts else None)
            values.append({**history.features(target), **{'focus_'+k: v for k,v in history.focus(target).items()}})
            if (i+1) % 1000 == 0:
                print('Player features', i+1, '/', len(frame), flush=True)
        result = pd.concat([frame.reset_index(drop=True), pd.DataFrame(values)], axis=1)
        result['player_schema'] = SCHEMA
        return result
    data = enrich(pd.read_csv(BASE/'rlin202_true_end_history_dataset.csv', float_precision='round_trip'))
    data.to_csv(output/'dataset.csv', index=False, float_format='%.17g')
    market = pd.read_csv(ROOT/'reports/market_gap_diagnosis_20261117_v1/components.csv', float_precision='round_trip')
    market_data = pd.read_csv(PROFILE/'market_features.csv', float_precision='round_trip')
    assert len(market_data) == len(market) == 52
    starts = {}
    for i, r in enumerate(market.to_dict('records')):
        probe = int(market_data.iloc[i].id)
        sources[probe] = sources[int(r['local_id'])]; starts[probe] = r['start']
        assert market_data.iloc[i]['start'] == r['asof']
    market_data = enrich(market_data, starts)
    market_data.to_csv(output/'market_features.csv', index=False, float_format='%.17g')
    map_data = []
    for r in read(MAPS/'dataset.json'):
        values = history.features(r)
        focus = {'focus_'+k: v for k,v in history.focus(r).items()}
        map_data.append({**r, 'features': {**r['features'], **values, 'player_schema': SCHEMA}, **focus})
    write(output/'map_dataset.json', map_data)
    # Actual-data prefix check: later observations and rosters cannot change earlier profiles.
    checks = []
    for position in (0, len(data)//2, len(data)-1):
        row = data.iloc[position].to_dict(); target = target_from_row(row, identity, sources, parents)
        at = instant(target['start'])
        prefix = PlayerHistory([h for h in history.observations if h.get('ended_at') and h.get('available_at')
                               and instant(h['ended_at']) < at and instant(h['available_at']) < at],
                              [s for s in history.snapshots if instant(s['assumed_available_at']) < at], historical=True)
        a,b = history.features(target), prefix.features(target)
        for key in a:
            np.testing.assert_equal(a[key], b[key])
        reverse = history.features({**target, 'team_a': target['team_b'], 'team_b':target['team_a']})
        for key in a:
            if key.endswith('_a'):
                np.testing.assert_equal(a[key], reverse[key[:-1]+'b'])
        checks.append(dict(id=int(row['id']), prefix_invariant=True, swap=True))
    write(output/'feature_checks.json', checks)
    return data, market, market_data, map_data


def coverage(feature):
    return {k: feature[k] for k in ('player_covered_a', 'player_covered_b', 'player_swing_covered_a',
            'player_swing_covered_b', 'focus_slice', 'focus_rank_a', 'focus_rank_b')}


def run(output):
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT/'reports'):
        raise ValueError('Use an isolated reports directory')
    output.mkdir(parents=True, exist_ok=False)
    protocol = read(STUDY/'protocol.json')
    assert protocol['fit_budget']['research_catboost_max'] == 16
    write(output/'protocol.json', protocol)
    protected = read(ROOT/'reports/model_market_transfer_20261117_v1/protected_before.json')
    assert all(sha(p) == h for p,h in protected.items())
    write(output/'protected_before.json', protected)
    inputs = [STUDY/'protocol.json', STUDY/'player_observations.json', STUDY/'probe/valve_capture.json',
              BASE/'rlin202_true_end_history_dataset.csv', MAPS/'dataset.json', MAPS/'domain_checks.json',
              PROFILE/'market_features.csv', SERIES/'predictions.csv', *sorted((STUDY/'probe').glob('vrs_*.md'))]
    write(output/'input_hashes.json', {str(p): sha(p) for p in inputs})
    write(output/'code_hashes.json', {str(p):sha(p) for p in [Path(__file__), ROOT/'scripts/player_strength_data.py', ROOT/'scripts/player_strength_models.py']})
    data, market, market_data, map_data = prepare(output)
    budget = FitBudget(output/'fit_ledger', 16)
    previous = pd.read_csv(SERIES/'predictions.csv', float_precision='round_trip')
    previous = previous[previous.model == 'BT_majority_link/half_CB'].set_index('id')
    btframe = pd.read_csv(BASE/'panda_history_dataset.csv', float_precision='round_trip').set_index('id')
    rows, checks = [], []
    for fold, group in previous.groupby('fold', sort=True):
        bo = joblib.load(SERIES/f'fold{fold}_BT_majority_link.joblib'); at = pd.Timestamp(bo.cutoff_)
        train = data[pd.to_datetime(data.end, utc=True, format='ISO8601') < at]
        val = data.set_index('id').loc[group.index]
        assert not set(train.id) & set(group.index)
        assert (pd.to_datetime(val.start, utc=True, format='ISO8601') >= at).all()
        smooth = apply_policy(bo.predict(btframe.loc[group.index]), btframe.loc[group.index], 'smooth')
        old_cb = joblib.load(BASE/f'fold{fold}_rlin202_true_end_history.joblib').predict(val)
        np.testing.assert_allclose((old_cb+smooth)/2, group.p, atol=1e-12, rtol=0)
        positions = np.flatnonzero(market.model_fold.to_numpy() == fold)
        np.testing.assert_allclose(joblib.load(BASE/f'fold{fold}_rlin202_true_end_history.joblib').predict(market_data.iloc[positions]), market.iloc[positions].p_cb, atol=1e-12, rtol=0)
        for kind in ('roster', 'rating', 'swing'):
            budget.claim(f'series_{fold}_{kind}')
            model = PlayerCatBoost(kind).fit(train, at)
            path = output/f'fold{fold}_series_{kind}.joblib'; joblib.dump(model, path)
            cb = model.predict(val); p = (cb+smooth)/2
            np.testing.assert_allclose(cb+model.predict(swap_rich(val)), 1, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(cb, joblib.load(path).predict(val))
            for i, (key, r) in enumerate(group.iterrows()):
                rows.append(dict(unit='series', cohort='full', fold=int(fold), model=kind, id=int(key),
                    series_id=str(key), start=r.start, y=int(r.y), p=float(p[i]), p_cb=float(cb[i]),
                    p_old=float(r.p), p_prior=float(smooth[i]), **coverage(val.loc[key])))
            mp = (model.predict(market_data.iloc[positions])+market.iloc[positions].p_bt_smooth.to_numpy())/2
            for position, probability in zip(positions, mp):
                r = market.iloc[position]; f = market_data.iloc[position]
                rows.append(dict(unit='series', cohort='market', fold=int(fold), model=kind, id=int(r.local_id),
                    series_id=str(r.local_id), start=r['asof'], match_start=r['start'], y=int(r.y), p=float(probability), p_old=float(r.p_model),
                    p_market=float(r.p_market), **coverage(f)))
            checks.append(dict(unit='series', fold=int(fold), model=kind, cutoff=at.isoformat(), train_ids=train.id.tolist(),
                               validation_ids=group.index.tolist(), swap=True, reload_exact=True, old_recipe_exact=True))
        print('Series player fold', fold, 'complete', flush=True)
    maps = {r['id']:r for r in map_data}
    old = pd.read_csv(MAPS/'predictions.csv', float_precision='round_trip')
    old = old[old.model == 'context_source_adr/half_latent'].set_index('map_id')
    latent = pd.read_csv(ROOT/'reports/map_native_missing_20261117_v1/bridge_verified/predictions.csv', float_precision='round_trip')
    latent = latent[latent.model == 'latent_map_prior'].set_index('map_id')
    for info in read(MAPS/'domain_checks.json'):
        if info['model'] != 'context_source_adr':
            continue
        fold = info['fold']; tr,va = ([maps[k] for k in info[field]] for field in ('train_ids', 'validation_ids'))
        assert not {r['series_id'] for r in tr} & {r['series_id'] for r in va}
        budget.claim(f'map_{fold}_swing')
        model = PlayerMapCatBoost().fit(tr, info['cutoff'])
        path = output/f'fold{fold}_map_swing.joblib'; joblib.dump(model, path)
        cb = model.predict(va); prior = latent.loc[info['validation_ids']].p.to_numpy(); p = (cb+prior)/2
        old_cb = joblib.load(MAPS/f'fold{fold}_context_source_adr.joblib').predict(va)
        np.testing.assert_allclose((old_cb+prior)/2, old.loc[info['validation_ids']].p, atol=1e-12, rtol=0)
        np.testing.assert_allclose(cb+model.predict(swap_maps(va)), 1, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(cb, joblib.load(path).predict(va))
        for i,r in enumerate(va):
            f = {**r['features'], **{k:r[k] for k in ('focus_slice','focus_rank_a','focus_rank_b')}}
            rows.append(dict(unit='map', cohort='full', fold=int(fold), model='swing', id=r['id'], series_id=r['series_id'],
                start=r['start'], y=r['team_a_win'], p=float(p[i]), p_cb=float(cb[i]), p_prior=float(prior[i]), p_old=float(old.loc[r['id']].p), **coverage(f)))
        checks.append({**info, 'model':'player_swing', 'unit':'map', 'swap':True, 'reload_exact':True, 'old_recipe_exact':True})
        print('Map player fold', fold, 'complete', flush=True)
    frame = pd.DataFrame(rows); frame.to_csv(output/'predictions.csv', index=False, float_format='%.17g')
    metrics, intervals = [], {}
    for key,g in frame.groupby(['unit','cohort','model']):
        unit, cohort, model = key
        assert len(g) == (498 if unit == 'map' else 52 if cohort == 'market' else 466)
        for name,part in [('pooled',g), *list(g.groupby('fold')), *[('focus:'+s,h) for s,h in g.groupby('focus_slice')]]:
            for variant,col in [('old','p_old'),(model,'p')]:
                metrics.append(dict(unit=unit,cohort=cohort,model=variant,comparison=model,slice=str(name),**scalar_metrics(part.y,part[col])))
        blocks = g.series_id if unit == 'map' else g.match_start.str[:10] if cohort == 'market' else g.start.str[:10]
        intervals['/'.join(key)] = paired_block_intervals(g.y,g.p,g.p_old,blocks,repeats=2000,seed=42)
        if cohort == 'market':
            intervals['/'.join(key)+'/market_gap'] = paired_block_intervals(g.y,g.p,g.p_market,blocks,repeats=2000,seed=42)
    assert len(list((output/'fit_ledger').glob('*.json'))) == 16
    assert all(sha(p) == h for p,h in protected.items())
    assert all(sha(p) == h for p,h in read(output/'input_hashes.json').items())
    pd.DataFrame(metrics).to_csv(output/'metrics.csv', index=False)
    write(output/'domain_checks.json', checks); write(output/'paired_intervals.json', intervals)
    write(output/'completion.json', dict(research_fits=16, production_unchanged=True, publishable=False,
        historical_availability_verified=False, cohorts_exposed=True, final_refit=False))
    print(pd.DataFrame(metrics).query("slice=='pooled'").to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)

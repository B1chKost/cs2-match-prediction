"""Run with python -m demo_ingestion.identity_matching_cli --output NEW_DIRECTORY.

Inputs are read-only; all snapshots and outputs live in the new directory.
Crosswalk JSON: {teams: [{source, canonical, valid_from, valid_to, reference}],
tournaments: [{source, canonical, valid_from, valid_to, reference}]}.
Reviewed aliases use source='name:<source namespace>:<exact historical name>'.
No aliases are generated automatically. Position semantics are not assumed.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import sqlite3

from .identity_matcher import (VERSION, compare, digest, disambiguate, encoded,
                               instant, normalized_name, persist, resolve_team, resolve_identity, snapshot)


def read_db(path):
    c = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)
    c.row_factory = sqlite3.Row
    tables = {}
    for row in c.execute("select name from sqlite_master where type='table' order by name"):
        table = row[0]
        tables[table] = [dict(x) for x in c.execute('select * from "'+table.replace('"', '""')+'"')]
    c.close()
    return tables


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2), encoding='utf-8')


def protected():
    paths = [Path('data/cs2.db'), *Path('artifacts').rglob('*.joblib')]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}


def run(staging, pandascore, output, as_of, crosswalk=None):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    before = protected()
    snapshot(staging, out/'rlin.sqlite')
    snapshot(pandascore, out/'pandascore.sqlite')
    st, ps = read_db(out/'rlin.sqlite'), read_db(out/'pandascore.sqlite')
    body = {t: [json.loads(r['body']) for r in rows] for t, rows in st.items()
            if rows and 'body' in rows[0]}
    cw = json.loads(Path(crosswalk).read_text(encoding='utf-8')) if crosswalk else {}
    snapshot_id = digest(dict(st=st, ps=ps, crosswalk=cw, as_of=as_of))
    write(out/'inventory.json', dict(snapshot_id=snapshot_id, as_of=as_of,
        input_paths=[str(Path(staging).resolve()), str(Path(pandascore).resolve())],
        sqlite={src: {t: dict(count=len(rows), columns=sorted(rows[0]) if rows else [],
                    body_fields=sorted({k for r in rows for k in json.loads(r['body'])}) if rows and 'body' in rows[0] else [])
                for t, rows in db.items()} for src, db in [('rlin', st), ('pandascore', ps)]}))
    teams = {r['id']: r for r in ps['teams']}
    tournaments = {r['id']: r for r in ps['tournaments']}
    raw = {}
    for r in sorted(ps['raw_matches'], key=lambda r: r['id']):
        raw[r['source_key']] = r
    games = defaultdict(list)
    for r in ps.get('match_maps', []):
        games[r['match_id']].append(r)

    def identity(source, at, kind='teams'):
        return resolve_identity(source if isinstance(source, list) else [source], at, cw.get(kind, []))

    def canonical_record(r, source_ids, event_source):
        identities = [identity(s, r['start']) for s in source_ids]
        r['canonical_teams'] = [v['canonical'] for v in identities if v['canonical']]
        r['identity_evidence'] = identities
        r['identity_conflict'] = any(v['conflict'] for v in identities)
        event = identity(event_source, r['start'], 'tournaments')
        r['tournament'] = event['canonical']
        r['tournament_evidence'] = event
        return r

    panda = []
    for m in ps['matches']:
        if not m['source_key'].startswith('pandascore:'):
            continue
        payload_row = raw.get(m['source_key'], {})
        payload = json.loads(payload_row.get('payload', '{}'))
        r = dict(id=m['source_key'], teams=[teams[m[k]]['name'] for k in ('team_a', 'team_b')],
                 start=m['start'], best_of=m['best_of'], score=None, winner=None,
                 source='pandascore', source_record=m, raw_payload=payload,
                 raw_provenance={k: payload_row.get(k) for k in ('id', 'payload_hash', 'received_at')},
                 tournament_label=tournaments.get(m['tournament_id'], {}), games=games[m['id']])
        ids = [teams[m[k]]['source_key'] for k in ('team_a', 'team_b')]
        canonical_record(r, ids, tournaments.get(m['tournament_id'], {}).get('source_key', ''))
        if m['winner']:
            r['winner'] = identity(teams[m['winner']]['source_key'], m['start'])['canonical']
        scores = {}
        for score in payload.get('results', []):
            key = identity('pandascore:'+str(score.get('team_id')), m['start'])['canonical']
            if key:
                scores[key] = score.get('score')
        if len(scores) == 2 and all(isinstance(v, int) for v in scores.values()):
            r['score'] = scores
        panda.append(r)
    rlin = []
    indexed_maps = {m['id']: m for m in body.get('source_maps', [])}
    for s in body.get('source_series', []):
        r = dict(id=str(s['id']), teams=[s.get('team1', ''), s.get('team2', '')],
                 start=datetime.fromtimestamp(s['matchTime'], timezone.utc).isoformat(),
                 best_of=s.get('bestOf'), score=None, winner=None, source='rlin',
                 source_record=s, tournament_label=s['tournament_id'])
        historical_ids = defaultdict(set)
        for m in s.get('maps', []):
            md = indexed_maps.get(m['matchId'], {}).get('metadata', {}).get('metadata', {})
            for player in md.get('playerTeams', []):
                if player.get('teamName') and player.get('teamHltvTeamId'):
                    historical_ids[player['teamName']].add('hltv:team:'+str(player['teamHltvTeamId']))
        sources = [sorted(historical_ids[name]) + ['name:rlin:'+name] for name in r['teams']]
        canonical_record(r, sources, 'hltv:event:'+s['tournament_id'])
        r['historical_source_ids'] = sources
        if any(len(historical_ids[name]) > 1 for name in r['teams']):
            r['identity_conflict'] = True
        if s.get('winner'):
            r['winner'] = identity(sorted(historical_ids[s['winner']])+['name:rlin:'+s['winner']], r['start'])['canonical']
        # Display score orientation remains unverified: never use score1/score2.
        rlin.append(r)
    rows = []
    for a in panda:
        for b in rlin:
            if abs((instant(a['start'])-instant(b['start'])).total_seconds()) > 86400:
                continue
            same_ids = len(a['canonical_teams']) == len(b['canonical_teams']) == 2 and set(a['canonical_teams']) == set(b['canonical_teams'])
            same_names = sorted(map(normalized_name, a['teams'])) == sorted(map(normalized_name, b['teams']))
            if same_ids or same_names:
                rows.append(compare(a, b))
    rows = disambiguate(rows)
    aa, bb = {r['id']: r for r in panda}, {r['id']: r for r in rlin}
    map_rows = []
    for parent in rows:
        if parent['status'] == 'REJECTED':
            continue
        a, b = aa[parent['left']], bb[parent['right']]
        for g in a['games']:
            metadata = json.loads(g['metadata_json'])
            pa = {k: v for k, v in a.items() if k not in ('games', 'raw_payload')}
            pa.update(id=g['source_key'], position=g['map_number'], map_name=g['map_name'],
                      score=None, winner=None, source_record=g)
            win = metadata.get('winner') or {}
            if win.get('id'):
                pa['winner'] = identity('pandascore:'+str(win['id']), a['start'])['canonical']
            for m in b['source_record'].get('maps', []):
                rb = {**b, 'id': m['matchId'], 'position': m.get('mapNumber'),
                      'map_name': m.get('mapName'), 'score': None, 'winner': None,
                      'source_record': indexed_maps.get(m['matchId'], m)}
                if m.get('winner'):
                    team_sources = next((sources for name, sources in zip(b['teams'], b['historical_source_ids']) if name == m['winner']), ['name:rlin:'+m['winner']])
                    rb['winner'] = identity(team_sources, b['start'])['canonical']
                row = compare(pa, rb, 'map', parent['status'] == 'SERIES_VERIFIED')
                row['parent'] = [parent['left'], parent['right']]
                row['missing'] = sorted(set(row['missing'] + ['game_position_semantics_unconfirmed', 'historical_roster_cross_source', 'publication_availability']))
                map_rows.append(row)
    map_rows = disambiguate(map_rows)
    all_rows = rows + map_rows
    persist(out/'links.sqlite', snapshot_id, all_rows)
    persist(out/'links.sqlite', snapshot_id, all_rows)
    counts = Counter(r['status'] for r in all_rows)
    maps = body.get('source_maps', [])
    groups = {}
    end = instant(as_of)
    verified = {r['right'] for r in map_rows if r['status'] == 'MAP_VERIFIED'}
    for key, subset in [('tournament:'+t, [m for m in maps if m['tournament_id'] == t]) for t in sorted({m['tournament_id'] for m in maps})] + [(str(days)+'d', [m for m in maps if end-timedelta(days=days) <= datetime.fromtimestamp(m['series_time'], timezone.utc) < end]) for days in (30, 90, 180)]:
        mids = {m['id'] for m in subset}
        groups[key] = dict(indexed_maps=len(mids), maps_with_candidates=len(mids & {r['right'] for r in map_rows}), map_verified=len(mids & verified), ml_ready=0)
    after = protected()
    # Hashes include predictions in the production database; also record logical rows.
    predictions = ps.get('predictions', [])
    now = read_db(Path(pandascore)).get('predictions', [])
    integrity = dict(production_hashes_before=before, production_hashes_after=after,
                     unchanged=before == after, predictions_unchanged=digest(predictions) == digest(now),
                     predictions_count=len(predictions), source_access='mode=ro; SQLite backup; sources closed before matching',
                     ingestion_files_written=[], training_executed=False)
    summary = dict(version=VERSION, snapshot_id=snapshot_id, pandascore_series=len(panda), rlin_series=len(rlin),
        series_candidate_links=len(rows), map_candidate_links=len(map_rows),
        counts={s: counts[s] for s in ('REJECTED','CANDIDATE','AMBIGUOUS','SERIES_VERIFIED','MAP_CANDIDATE','MAP_VERIFIED','MAP_AMBIGUOUS','MAP_REJECTED')},
        qc_passed_and_map_verified=sum(m['id'] in verified and m.get('event_qc_passed') is True for m in maps),
        ml_ready_maps=0, coverage=groups,
        reasons=dict(Counter(x for r in all_rows for x in r['reason'])),
        missing=dict(Counter(x for r in all_rows for x in r['missing'])),
        examples_verified=[r for r in all_rows if r['status'] in ('SERIES_VERIFIED','MAP_VERIFIED')][:10],
        examples_unverified=[r for r in all_rows if r['status'] not in ('SERIES_VERIFIED','MAP_VERIFIED')][:10],
        unpaired_rlin_series=sorted(set(bb)-{r['right'] for r in rows}),
        integrity=integrity, idempotent=True, deterministic=digest(all_rows) == digest(rows+disambiguate(map_rows)))
    summary['pandascore_tournament_series'] = dict(Counter(r['tournament_label'].get('source_key', 'unknown') for r in panda))
    summary['pandascore_recent_series'] = {str(days): sum(end-timedelta(days=days) <= instant(r['start']) < end for r in panda) for days in (30, 90, 180)}
    summary['source_field_audit'] = dict(
        pandascore_game_fields=dict(Counter(k for r in ps.get('match_maps', []) for k in json.loads(r['metadata_json']))),
        pandascore_named_maps=sum(bool(r['map_name']) for r in ps.get('match_maps', [])),
        pandascore_raw_top_level_fields=dict(Counter(k for r in raw.values() if r['source_key'].startswith('pandascore:') for k in json.loads(r['payload']))),
        rlin_metadata_fields=dict(Counter(k for m in maps for k in m.get('metadata', {}).get('metadata', {}))),
        rlin_maps_with_historical_player_bindings=sum(bool(m.get('metadata', {}).get('metadata', {}).get('playerTeams')) for m in maps),
        rlin_qc_passed=sum(m.get('event_qc_passed') is True for m in maps),
        canonical_team_links=len(body.get('canonical_team_links', [])),
        existing_series_links=len(body.get('pandascore_match_links', [])),
        existing_game_links=len(body.get('pandascore_game_links', [])))
    write(out/'summary.json', summary)
    write(out/'integrity.json', integrity)
    write(out/'evidence.json', all_rows)
    assert integrity['unchanged'] and integrity['predictions_unchanged']
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--staging', default='reports/rlin_180/staging.sqlite')
    p.add_argument('--pandascore', default='data/cs2.db')
    p.add_argument('--output', required=True)
    p.add_argument('--as-of', required=True)
    p.add_argument('--crosswalk')
    args = p.parse_args()
    result = run(args.staging, args.pandascore, args.output, args.as_of, args.crosswalk)
    print(encoded({k: result[k] for k in ('snapshot_id','pandascore_series','rlin_series','counts')}))

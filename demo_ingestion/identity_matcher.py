"""Offline evidence matcher. Normalized IDs must come from reviewed crosswalks.

No ingestion imports, ORM, HTTP, raw parsing, feature building or training.
Results describe retrospective identity, never historical feature availability.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3

VERSION = 'identity-matcher-v1'


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def instant(value):
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError('Explicit UTC offset required')
    return dt.astimezone(timezone.utc)


def resolve_team(source, at, links):
    """Dated reviewed source IDs or aliases; never infer a roster from names."""
    candidates = [x for x in links if x['source'] == source and x.get('reference')
                  and instant(x['valid_from']) <= instant(at) < instant(x['valid_to'])]
    ids = {x['canonical'] for x in candidates}
    return dict(canonical=next(iter(ids)) if len(ids) == 1 else None,
                conflict=len(ids) > 1, evidence=candidates)


def resolve_identity(sources, at, links):
    """Sources in reliability order: external IDs, source IDs, dated aliases.

    A lower-priority contradiction quarantines rather than overriding an ID.
    """
    results = [(s, resolve_team(s, at, links)) for s in sources]
    ids = {r['canonical'] for _, r in results if r['canonical']}
    conflict = len(ids) > 1 or any(r['conflict'] for _, r in results)
    selected = next((s for s, r in results if r['canonical']), None)
    return dict(canonical=next(iter(ids)) if len(ids) == 1 and not conflict else None,
                conflict=conflict, selected_source=selected,
                evidence=[e for _, r in results for e in r['evidence']])


def compare(a, b, level='series', parent_verified=False):
    """Compare canonical, team-keyed scores only. Display scores are opaque.

    map_identity denotes an independently sourced shared map ID, not position.
    Identity references are required on both sides of that bridge.
    """
    prefix = 'MAP_' if level == 'map' else ''
    reasons, missing, checks = [], [], {}
    for key in ('tournament', 'best_of', 'winner'):
        av, bv = a.get(key), b.get(key)
        checks[key] = av is not None and bv is not None and av == bv
        if av is not None and bv is not None and av != bv:
            reasons.append(key + '_conflict')
        if av is None or bv is None:
            missing.append(key)
    ac, bc = a.get('canonical_teams', []), b.get('canonical_teams', [])
    checks['canonical_teams'] = len(set(ac)) == len(set(bc)) == 2 and set(ac) == set(bc)
    if len(set(ac)) == len(set(bc)) == 2 and set(ac) != set(bc):
        reasons.append('external_team_ids_conflict')
    if a.get('identity_conflict') or b.get('identity_conflict'):
        reasons.append('external_team_ids_conflict')
    if not checks['canonical_teams']:
        missing.append('reviewed_canonical_team_crosswalk')
    try:
        checks['time'] = abs((instant(a['start']) - instant(b['start'])).total_seconds()) <= 3600
        if not checks['time']:
            reasons.append('time_conflict')
    except (KeyError, ValueError, TypeError):
        checks['time'] = False
        missing.append('timezone_aware_time')
    av, bv = a.get('score'), b.get('score')
    oriented = (isinstance(av, dict) and isinstance(bv, dict)
                and set(av) == set(bv) == set(ac) and len(ac) == 2)
    checks['score'] = oriented and av == bv
    if oriented and av != bv:
        reasons.append('canonical_score_conflict')
    if not oriented:
        missing.append('canonical_team_keyed_score')
    if level == 'map':
        if a.get('map_name') and b.get('map_name') and a['map_name'] != b['map_name']:
            reasons.append('map_name_conflict')
        checks['map_name'] = bool(a.get('map_name')) and a.get('map_name') == b.get('map_name')
        checks['parent_series'] = parent_verified
        checks['independent_map_identity'] = bool(a.get('map_identity')) and a.get('map_identity') == b.get('map_identity') and bool(a.get('identity_reference')) and bool(b.get('identity_reference')) and bool(a.get('identity_origin')) and bool(b.get('identity_origin')) and a['identity_origin'] != b['identity_origin']
        for key in ('map_name', 'parent_series', 'independent_map_identity'):
            if not checks[key]:
                missing.append(key)
    status = prefix + 'REJECTED' if reasons else (prefix + 'VERIFIED' if all(checks.values()) else prefix + 'CANDIDATE')
    if status == 'VERIFIED':
        status = 'SERIES_VERIFIED'
    return dict(left=a['id'], right=b['id'], level=level, status=status,
                confidence=sum(bool(v) for v in checks.values()) / len(checks),
                reason=reasons or (['independent_checks_agree'] if all(checks.values()) else ['insufficient_evidence']),
                missing=sorted(set(missing)), checks=checks, version=VERSION,
                evidence={'left': a, 'right': b}, ml_ready=False)


def disambiguate(rows):
    active = [r for r in rows if not r['status'].endswith('REJECTED')]
    lc, rc = Counter(r['left'] for r in active), Counter(r['right'] for r in active)
    for r in active:
        if lc[r['left']] > 1 or rc[r['right']] > 1:
            r['status'] = 'MAP_AMBIGUOUS' if r['level'] == 'map' else 'AMBIGUOUS'
            r['reason'] = ['alternative_correspondences']
    return sorted(rows, key=lambda r: (r['level'], r['left'], r['right']))


def match_all(left, right, level='series', parent_verified=False):
    return disambiguate([compare(a, b, level, parent_verified) for a in left for b in right])


def snapshot(source, destination):
    """Short read transaction, materialized then released; no writer held during matching."""
    destination = Path(destination)
    if destination.exists():
        raise ValueError('Snapshot destination exists')
    with sqlite3.connect(Path(source).resolve().as_uri() + '?mode=ro', uri=True, timeout=1) as src:
        with sqlite3.connect(destination) as dst:
            src.backup(dst, pages=128, sleep=0.01)


def persist(path, snapshot_id, rows):
    path = Path(path)
    if path.exists():
        with sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True) as c:
            tables = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
        if tables - {'links'}:
            raise ValueError('Refusing non-matcher database')
    with sqlite3.connect(path) as c:
        c.execute('create table if not exists links(snapshot text, version text, level text, left_id text, right_id text, status text, body text, primary key(snapshot,version,level,left_id,right_id))')
        c.execute("create unique index if not exists unique_verified_left on links(snapshot,version,level,left_id) where status in ('SERIES_VERIFIED','MAP_VERIFIED')")
        c.execute("create unique index if not exists unique_verified_right on links(snapshot,version,level,right_id) where status in ('SERIES_VERIFIED','MAP_VERIFIED')")
        for r in rows:
            key = (snapshot_id, VERSION, r['level'], r['left'], r['right'])
            old = c.execute('select body from links where snapshot=? and version=? and level=? and left_id=? and right_id=?', key).fetchone()
            if old and old[0] != encoded(r):
                raise ValueError('Evidence conflict for immutable snapshot')
            c.execute('insert or ignore into links values(?,?,?,?,?,?,?)', (*key, r['status'], encoded(r)))


def normalized_name(value):
    return re.sub(r'[^\w]', '', value.casefold())

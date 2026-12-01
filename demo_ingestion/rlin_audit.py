"""Read-only capture accounting; candidates never grant admission."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta


def capture_inventory(selected, maps, blobs, results, as_of, completion_marker):
    selected_set = set(selected)
    map_ids = [m['id'] for m in maps]
    blob_ids = [b['id'] for b in blobs]
    downloaded = set(blob_ids)
    parsed = {k for k, r in results.items() if r.get('lossless_roundtrip')
              and r.get('repeat_export_identical') and not r.get('processing_error')}
    qc = {k for k, r in results.items() if r.get('event_qc_passed')}
    metrics = {k for k, r in results.items() if r.get('metrics_calculated')}
    failures = sorted(k for k, r in results.items() if r.get('processing_error'))
    out_of_scope = sorted((set(map_ids) | downloaded | set(results)) - selected_set)
    duplicate_ids = sorted(k for k, n in Counter(blob_ids).items() if n > 1)
    digests = defaultdict(list)
    for b in blobs:
        digests[b['sha256']].append(b['id'])
    end = datetime.fromisoformat(as_of.replace('Z', '+00:00'))
    if end.tzinfo is None:
        raise ValueError('Explicit as_of timezone required')
    recent = {}
    for days in (30, 90, 180):
        within = {m['id'] for m in maps if m.get('series_time') is not None
                  and end - timedelta(days=days) <= datetime.fromtimestamp(m['series_time'], end.tzinfo) < end}
        recent[str(days)] = dict(selected=len(within & selected_set), downloaded=len(within & downloaded),
            processed=len(within & parsed), qc_passed=len(within & qc), metrics=len(within & metrics),
            quarantined=len((set(results) - qc) & within),
            independently_verified=sum(m['id'] in within and m.get('independent_verified') is True for m in maps),
            ml_ready=sum(m['id'] in within and m.get('ml_ready') is True for m in maps))
    complete = (bool(selected_set) and bool(completion_marker) and not out_of_scope and not duplicate_ids
        and len(selected) == len(selected_set) and len(map_ids) == len(set(map_ids))
        and set(map_ids) == downloaded == set(results) == parsed == selected_set and not failures)
    return dict(complete=complete, selected=len(selected_set), downloaded=len(downloaded),
        processed=len(results), successfully_processed=len(parsed), quarantined=len(set(results) - qc),
        missing_downloads=sorted(selected_set - downloaded), processing_failures=failures,
        pending_processing=sorted(downloaded - set(results)), duplicate_blob_ids=duplicate_ids,
        duplicate_payloads={h: sorted(set(ids)) for h, ids in digests.items() if len(set(ids)) > 1},
        unique_payloads=len(digests), out_of_scope=out_of_scope, recent=recent)


def quarantine_groups(details):
    groups = defaultdict(set)
    known = {'steamids', 'roster_identity', 'sides', 'winner', 'side_sequence'}
    for r in details:
        key = r['id']
        if any(x.get('missing') for x in r.get('observed_round_issues', [])):
            groups['missing_participant'].add(key)
        if r.get('missing_team_ids'):
            groups['missing_teamHltvTeamId'].add(key)
        if r.get('metadata_roster_size') != 10 or {'steamids', 'roster_identity'} & set(r.get('errors', [])):
            groups['invalid_roster'].add(key)
        for error in r.get('errors', []):
            groups[error if error in known else 'other:' + error].add(key)
        if r.get('processing_error'):
            groups['processing_failure'].add(key)
    return {cause: sorted(ids) for cause, ids in sorted(groups.items())}

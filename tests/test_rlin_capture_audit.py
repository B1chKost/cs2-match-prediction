from datetime import datetime, timezone

import pytest

from demo_ingestion.rlin_audit import capture_inventory, quarantine_groups

pytestmark = pytest.mark.fast
AS_OF = '2026-11-15T00:00:00+00:00'


def fixture_records():
    ts = datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp()
    maps = [dict(id='a', series_time=ts, independent_verified=False, ml_ready=False)]
    blobs = [dict(id='a', sha256='digest')]
    results = {'a': dict(lossless_roundtrip=True, repeat_export_identical=True,
                          event_qc_passed=True, metrics_calculated=True)}
    return maps, blobs, results


def test_complete_requires_successful_processing_and_exact_scope():
    maps, blobs, results = fixture_records()
    assert capture_inventory(['a'], maps, blobs, results, AS_OF, True)['complete']
    results['a'] = dict(processing_error='cannot decode')
    audit = capture_inventory(['a'], maps, blobs, results, AS_OF, True)
    assert not audit['complete']
    assert audit['processing_failures'] == ['a']
    assert audit['quarantined'] == 1
    assert not capture_inventory(['a', 'b'], maps, blobs, results, AS_OF, True)['complete']


def test_duplicates_and_extra_entries_block_completion():
    maps, blobs, results = fixture_records()
    audit = capture_inventory(['a'], maps, blobs + blobs, results, AS_OF, True)
    assert not audit['complete']
    assert audit['duplicate_blob_ids'] == ['a']
    audit = capture_inventory(['a'], maps, blobs + [dict(id='extra', sha256='other')], results, AS_OF, True)
    assert not audit['complete']
    assert audit['out_of_scope'] == ['extra']


def test_shared_cas_content_reported_without_deleting_maps():
    maps, blobs, results = fixture_records()
    maps.append(dict(maps[0], id='b'))
    blobs.append(dict(blobs[0], id='b'))
    results['b'] = dict(results['a'])
    audit = capture_inventory(['a', 'b'], maps, blobs, results, AS_OF, True)
    assert audit['unique_payloads'] == 1
    assert audit['duplicate_payloads'] == {'digest': ['a', 'b']}
    assert audit['downloaded'] == 2


def test_coverage_has_strict_as_of_boundary_and_never_promotes_candidates():
    maps, blobs, results = fixture_records()
    boundary = datetime(2026, 11, 15, tzinfo=timezone.utc).timestamp()
    maps.extend([dict(id='future', series_time=boundary),
                 dict(id='old', series_time=boundary - 180 * 86400),
                 dict(id='too_old', series_time=boundary - 180 * 86400 - 1)])
    audit = capture_inventory([m['id'] for m in maps], maps, blobs, results, AS_OF, False)
    assert audit['recent']['30']['selected'] == 1
    assert audit['recent']['180']['selected'] == 2
    assert audit['recent']['180']['downloaded'] == 1
    assert audit['recent']['180']['qc_passed'] == 1
    assert audit['recent']['180']['ml_ready'] == 0


def test_quarantine_groups_overlap_and_preserve_specific_causes():
    details = [dict(id='a', metadata_roster_size=11, missing_team_ids=['p'],
                    errors=['side_sequence', 'event_ticks'],
                    observed_round_issues=[dict(missing=['q'])])]
    groups = quarantine_groups(details)
    for cause in ('missing_participant', 'missing_teamHltvTeamId', 'invalid_roster', 'side_sequence', 'other:event_ticks'):
        assert groups[cause] == ['a']

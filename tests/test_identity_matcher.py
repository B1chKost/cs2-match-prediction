import copy
import sqlite3

import pytest

from demo_ingestion.identity_matcher import resolve_team, compare, match_all, persist, snapshot

pytestmark = pytest.mark.fast


def record(key='p', **kw):
    return dict(id=key, teams=['a', 'b'], canonical_teams=['A', 'B'],
                start='2026-05-20T10:00:00Z', tournament='E', best_of=3,
                winner='A', score={'A': 2, 'B': 1}, **kw)


@pytest.mark.parametrize('bo', [1, 3, 5])
def test_swap_and_timezone(bo):
    a, b = record(), record('r')
    a['best_of'] = b['best_of'] = bo
    b.update(teams=['b', 'a'], canonical_teams=['B', 'A'], start='2026-05-20T13:00:00+03:00')
    assert compare(a, b)['status'] == 'SERIES_VERIFIED'


def test_names_never_verify_and_tournament_conflicts_reject():
    a, b = record(), record('r')
    b['canonical_teams'] = []
    assert compare(a, b)['status'] == 'CANDIDATE'
    b['tournament'] = 'other'
    assert compare(a, b)['status'] == 'REJECTED'


def test_ambiguity_is_not_promoted():
    rows = match_all([record()], [record('r1'), record('r2')])
    assert {r['status'] for r in rows} == {'AMBIGUOUS'}


def test_dated_alias_and_conflicting_ids():
    links = [dict(source='old', canonical='A', valid_from='2026-01-01T00:00:00Z',
                  valid_to='2026-06-01T00:00:00Z', reference='review:1')]
    assert resolve_team('old', '2026-05-01T00:00:00Z', links)['canonical'] == 'A'
    assert resolve_team('old', '2026-07-01T00:00:00Z', links)['canonical'] is None
    links.append({**links[0], 'canonical': 'B'})
    assert resolve_team('old', '2026-05-01T00:00:00Z', links)['conflict']


def test_map_position_alone_and_missing_roster_never_verify():
    a, b = record(), record('r')
    a.update(position=1, map_name=None)
    b.update(position=1, map_name='de_nuke')
    r = compare(a, b, level='map', parent_verified=True)
    assert r['status'] == 'MAP_CANDIDATE'
    assert 'independent_map_identity' in r['missing']


def test_map_winner_conflict_and_unoriented_score():
    a, b = record(), record('r')
    b['winner'] = 'B'
    assert compare(a, b, level='map')['status'] == 'MAP_REJECTED'
    b['winner'] = 'A'
    a['score'], b['score'] = '13-5', '5-13'
    assert compare(a, b, level='map')['status'] == 'MAP_CANDIDATE'


def test_independent_map_bridge_and_incomplete_parent():
    a, b = record(), record('r')
    for r in (a, b):
        r.update(map_name='de_nuke', map_identity='hltv:mapstats:123',
                 identity_origin=r['id'], identity_reference='saved:'+r['id'])
    assert compare(a, b, level='map', parent_verified=True)['status'] == 'MAP_VERIFIED'
    assert compare(a, b, level='map')['status'] == 'MAP_CANDIDATE'


def test_incomplete_series_stays_candidate():
    a, b = record(), record('r')
    b['score'] = None
    assert compare(a, b)['status'] == 'CANDIDATE'


def test_claimed_score_with_wrong_team_keys_cannot_verify():
    a, b = record(), record('r')
    a['score'] = b['score'] = {'X': 13, 'Y': 5}
    assert compare(a, b)['status'] == 'CANDIDATE'


def test_future_alias_is_not_historical_evidence():
    links = [dict(source='x', canonical='A', valid_from='2026-06-01T00:00:00Z',
                  valid_to='2027-01-01T00:00:00Z', reference='review:2')]
    assert resolve_team('x', '2026-05-01T00:00:00Z', links)['canonical'] is None


def test_conflicting_mapping_rejects_and_same_origin_is_not_independent():
    a, b = record(), record('r')
    a['identity_conflict'] = True
    assert compare(a, b)['status'] == 'REJECTED'
    a['identity_conflict'] = False
    for r in (a, b):
        r.update(map_identity='hltv:123', identity_origin='rlin', identity_reference='snapshot', map_name='de_nuke')
    assert compare(a, b, 'map', True)['status'] == 'MAP_CANDIDATE'


def test_store_refuses_ingestion_namespace(tmp_path):
    db = tmp_path/'staging.sqlite'
    with sqlite3.connect(db) as c:
        c.execute('create table source_maps(id text)')
    with pytest.raises(ValueError, match='non-matcher'):
        persist(db, 's', [])


def test_external_id_precedes_alias_and_detects_disagreement():
    from demo_ingestion.identity_matcher import resolve_identity
    base = dict(valid_from='2026-01-01T00:00:00Z', valid_to='2027-01-01T00:00:00Z', reference='review')
    links = [{**base, 'source': 'hltv:team:1', 'canonical': 'A'},
             {**base, 'source': 'name:old', 'canonical': 'B'}]
    result = resolve_identity(['hltv:team:1', 'name:old'], '2026-05-01T00:00:00Z', links)
    assert result['conflict'] and result['canonical'] is None
    links[1]['canonical'] = 'A'
    assert resolve_identity(['hltv:team:1', 'name:old'], '2026-05-01T00:00:00Z', links)['selected_source'] == 'hltv:team:1'


def test_idempotent_versioned_store_and_snapshot(tmp_path):
    source = tmp_path/'source.sqlite'
    with sqlite3.connect(source) as c:
        c.execute('create table items(id integer)')
        c.execute('insert into items values(1)')
    snap = tmp_path/'snapshot.sqlite'
    snapshot(source, snap)
    with sqlite3.connect(source) as c:
        c.execute('insert into items values(2)')
    with sqlite3.connect(snap) as c:
        assert c.execute('select count(*) from items').fetchone()[0] == 1
    rows = match_all([record()], [record('r')])
    out = tmp_path/'links.sqlite'
    persist(out, 'snapshot1', rows)
    persist(out, 'snapshot1', list(reversed(rows)))
    with sqlite3.connect(out) as c:
        assert c.execute('select count(*) from links').fetchone()[0] == 1
    changed = copy.deepcopy(rows)
    changed[0]['status'] = 'REJECTED'
    with pytest.raises(ValueError, match='conflict'):
        persist(out, 'snapshot1', changed)

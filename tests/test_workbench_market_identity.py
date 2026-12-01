import pytest

from scripts import workbench_forecast as wb


pytestmark = pytest.mark.fast


def test_workbench_resolves_main_roster_before_focus_filter_without_changing_study():
    from types import SimpleNamespace
    import pandas as pd

    by_id = {1: 'pandascore:136497', 2: 'pandascore:138101', 3: 'pandascore:138602'}
    raw = {'opponents': [{'opponent': {'id': 1, 'name': 'Inner Circle Esports'}},
                         {'opponent': {'id': 2, 'name': 'Inner Circle Academy'}}]}
    target = dict(source_key='fixture', status='not_started', winner=None, end=None, best_of=3,
                  team_a=1, team_b=2, start='2026-11-20T12:00Z')
    collector = SimpleNamespace(team=lambda i: i, canonical_team=by_id.__getitem__,
                                normalized_target=lambda *args: target)
    snap = dict(nominal_date='2026-11-02T00:00Z', captured_at='2026-11-17T17:00Z',
                teams={'hltv:team:13117': {'rank': 30}, 'pandascore:138101': {'rank': 110}})
    state = dict(cache={'upcoming': [raw], 'available_at': '2026-11-18T08:00Z'},
                 observed={}, snapshots=[snap])
    focus = wb.upcoming(collector, state, pd.Timestamp('2026-11-18T12:00Z'))['fixture']['focus']
    assert (focus['rank_a'], focus['rank_b'], focus['eligible']) == (30, 110, True)
    assert collector.canonical_team(1) == 'pandascore:136497'
    assert wb.workbench_team('pandascore:138602') == 'pandascore:138602'


def test_map_history_and_vrs_use_same_reviewed_key_and_reject_conflicting_ratings():
    original = {'team_a': 'pandascore:136497', 'team_b': 'pandascore:138101'}
    fixed = wb.map_team_ids(original)
    assert fixed == {'team_a': 'hltv:team:13117', 'team_b': 'pandascore:138101'}
    assert original['team_a'] == 'pandascore:136497'
    snap = {'teams': {'pandascore:136497': {'rank': 30, 'points': 1423}}}
    assert wb.workbench_snapshot(snap)['teams']['hltv:team:13117']['rank'] == 30
    snap['teams']['hltv:team:13117'] = {'rank': 31, 'points': 1400}
    assert 'hltv:team:13117' not in wb.workbench_snapshot(snap)['teams']

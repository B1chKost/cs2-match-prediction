from copy import deepcopy

import pytest

from scripts import valve_lineup_history as roster

pytestmark = pytest.mark.fast

DETAIL = """### Roster Details<br />
Team Name: Alpha<br />
Roster: a, b, c, d, e<br />

| Match Played | Match ID | Date | Opponent | W/L | Age Weight | Event Weight | Bounty Collected | Opponent Network | LAN Wins | H2H Adj. | Roster |
| -: | -: | :- | :- | :- | :- | :- | :- | :- | :- | -: | :- |
| 3 | 100 | 2026-10-01 | Beta | W | 1.000 | - | - | - | - | 1 | a, b, c, d, e |
| 2 | 101 | 2026-09-05 | Beta | L | 0.950 | - | - | - | - | 1 | a, b, c, d, f |
| 1 | 104 | 2026-08-10 | Gamma | W | 0.700 | - | - | - | - | 1 | a, b, c, e, f |
"""
NAMES = {1: 'Alpha', 2: 'Beta', 3: 'Gamma'}
SEEN = '2026-10-05T22:00:00Z'


def series(key, day, opponent, winner):
    return dict(source_key=key, status='finished', start=f'{day}T18:00:00Z', end=f'{day}T21:00:00Z',
                team_a=1, team_b=opponent, winner=winner)


def test_match_selection_is_unique_and_result_is_only_corroboration():
    page = roster.parse_detail(DETAIL)
    assert page.team == 'Alpha'
    assert page.ranked == ('a', 'b', 'c', 'd', 'e')
    items = [
        series('pandascore:101', '2026-10-01', 2, 1),
        series('pandascore:102', '2026-09-05', 2, 1),
        series('pandascore:103', '2026-09-05', 2, 2),
        series('pandascore:104', '2026-08-10', 3, 3),
    ]
    linked, audit = roster.link_page(page, items, NAMES, SEEN)
    assert [(x['match_id'], x['team_id']) for x in linked] == [('pandascore:101', 1)]
    assert audit == {'linked': 1, 'ambiguous': 1, 'winner_conflict': 1}
    with pytest.raises(ValueError, match='roster'):
        roster.parse_detail(DETAIL.replace('a, b, c, d, e', 'a, b, c, d, a', 1))


def test_context_needs_real_receipt_and_excludes_target_and_future():
    items = [
        series('pandascore:target', '2026-10-01', 2, 1),
        series('pandascore:previous', '2026-09-05', 2, 2),
        series('pandascore:older', '2026-08-10', 3, 1),
    ]
    observations, _ = roster.link_page(roster.parse_detail(DETAIL), items, NAMES, SEEN)
    five = ['E', 'C', 'A', 'D', 'B']
    at_receipt = roster.roster_context(observations, 1, 'pandascore:target', five, SEEN)
    assert at_receipt['series_90d'] == 0
    assert at_receipt['retained_last'] is None
    a = roster.roster_context(observations, 1, 'pandascore:target', five, '2026-10-06T12:00:00Z')
    assert a['series_90d'] == 2
    assert a['same_five_90d'] == 0
    assert a['four_plus_90d'] == 2
    assert a['retained_last'] == 4
    assert a['last_match'] == 'pandascore:previous'
    conflict = deepcopy(observations[1])
    conflict['players'] = ['a', 'b', 'c', 'd', 'h']
    with pytest.raises(ValueError, match='Conflicting'):
        roster.roster_context([*observations, conflict], 1, 'different', five, '2026-10-06T12:00:00Z')


def test_verified_betclic_apogee_alias_links_only_the_senior_team():
    page = roster.parse_detail(DETAIL.replace('Team Name: Alpha', 'Team Name: Betclic'))
    match = series('pandascore:101', '2026-10-01', 2, 1)
    exact, _ = roster.link_page(page, [match], {1: 'Apogee Esports', 2: 'Beta'}, SEEN)
    academy, _ = roster.link_page(page, [match], {1: 'Apogee Esports Academy', 2: 'Beta'}, SEEN)
    assert len(exact) == 1
    assert academy == []

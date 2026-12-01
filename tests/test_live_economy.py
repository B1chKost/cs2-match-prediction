import json

import pytest

from scripts.live_map_score import map_probability

pytestmark = pytest.mark.fast


def test_equipment_buy_labels_use_team_total():
    from app.hud_panel import buy_label
    assert [buy_label(v) for v in (None, 0, 4999, 5000, 19999, 20000)] == [
        None, 'Эко', 'Эко', 'Частичная закупка', 'Частичная закупка', 'Полная закупка']


@pytest.mark.parametrize('score', [(0, 0), (5, 5), (12, 11), (12, 12), (15, 14), (16, 15)])
def test_economy_preserves_neutral_baseline_and_team_swap(score):
    from scripts.live_map_economy import TeamEconomy, economy_probability

    weak = TeamEconomy(('Glock-18',)*5, (0,)*5, 1400)
    strong = TeamEconomy(('AK-47',)*5, (3000,)*5, 2900)
    a, b = score
    base = map_probability(a, b, .59, .5)
    assert economy_probability(a, b, .59, strong, strong) == pytest.approx(base)
    p = economy_probability(a, b, .59, strong, weak)
    assert p > base
    assert p + economy_probability(b, a, .41, weak, strong) == pytest.approx(1)


def test_reserve_moves_second_round_only_when_economy_carries():
    from scripts.live_map_economy import TeamEconomy, economy_probability

    def side(cash, bonus):
        return TeamEconomy(('AK-47',)*5, (cash,)*5, bonus)

    weak = side(0, 1400)
    for score in [(5, 5), (12, 12)]:
        assert economy_probability(*score, .5, side(3000, 1400), weak) > .5
        assert economy_probability(*score, .5, side(0, 3400), weak) > .5
    for score in [(6, 5), (12, 11), (14, 12)]:
        assert economy_probability(*score, .5, side(3000, 3400), weak) == pytest.approx(
            map_probability(*score, .5, .5))
    assert economy_probability(13, 11, .5, weak, side(3000, 3400)) == 1


def test_unknown_bonus_uses_only_observed_cash_difference():
    from scripts.live_map_economy import TeamEconomy, economy_probability
    def side(cash, bonus):
        return TeamEconomy(('AK-47',)*5, (cash,)*5, bonus)
    p = economy_probability(5, 5, .5, side(500, None), side(100, 3400))
    assert p == economy_probability(5, 5, .5, side(500, 1400), side(100, 1400))
    assert p > .5


def test_import_binds_economy_to_the_selected_teams_and_score():
    from scripts.live_map_economy import TeamEconomy, parse_economy

    players = [{'weapon': 'AWP', 'cash': 0}]*5
    raw = dict(schema='live-map-economy-v1', score=[5, 5], teams=[
        dict(name='Alpha', loss_bonus=1900, players=players),
        dict(name='Beta', loss_bonus=1400, players=players),
    ])
    assert parse_economy(json.dumps(raw).encode(), ['Alpha', 'Beta'], (5, 5))[0] == TeamEconomy(
        ('AWP',)*5, (0,)*5, 1900)
    for names, score in [(['Beta', 'Alpha'], (5, 5)), (['Alpha', 'Beta'], (6, 5))]:
        with pytest.raises(ValueError):
            parse_economy(json.dumps(raw).encode(), names, score)
    for invalid in [True, float('nan'), float('inf'), -1, 1.5]:
        with pytest.raises(ValueError):
            TeamEconomy(('AWP',)*5, (invalid,)*5, 1900)
    with pytest.raises(ValueError):
        TeamEconomy(('missing',)*5, (0,)*5, 1900)
def test_equipment_total_swap_and_equal_value():
    from scripts.live_map_economy import equipment_probability
    from scripts.live_map_score import map_probability
    p = equipment_probability(5, 4, .6, 25000, 5000)
    assert p > map_probability(5, 4, .6, .5)
    assert abs(p + equipment_probability(4, 5, .4, 5000, 25000) - 1) < 1e-10
    assert abs(equipment_probability(5, 4, .6, 0, 0) - map_probability(5, 4, .6, .5)) < 1e-10


def test_equipment_scenario_rejects_invalid_money_and_preserves_terminal_score():
    from scripts.live_map_economy import equipment_probability

    for invalid in (True, -1, float('nan'), float('inf'), 100_001):
        with pytest.raises(ValueError):
            equipment_probability(0, 0, .5, invalid, 100)
    assert equipment_probability(13, 8, .01, 0, 30_000) == 1


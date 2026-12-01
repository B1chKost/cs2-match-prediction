import pytest


@pytest.mark.fast
def test_sequence_respects_absorbing_map_point_and_team_swap():
    from scripts.live_buy_sequence import sequence_probability
    from scripts.live_map_score import map_probability

    p = sequence_probability(12, 10, .7, .9, .4)
    assert p == pytest.approx(.7 + .3 * (.4 + .6 * .5))
    assert sequence_probability(10, 12, .3, .6, .1) == pytest.approx(1 - p)
    assert sequence_probability(4, 2, .5, .5, .5) == pytest.approx(map_probability(4, 2, .5, .5))


@pytest.mark.fast
def test_inventory_and_buy_boundaries():
    from scripts.live_buy_sequence import buy, power

    assert [buy(x) for x in (4999, 5000, 19999, 20000)] == [0, 1, 1, 2]
    assert power('["Karambit","USP-S","FAMAS","Flashbang"]') == 3
    assert power('["MP7","Glock-18"]') == 2
    assert power('["USP-S"]') == 0


@pytest.mark.fast
def test_inventory_group_counts_distinct_grenades_and_one_main_weapon():
    from scripts.live_inventory_study import inventory_counts

    counts = inventory_counts('["USP-S","FAMAS","Flashbang","Flashbang","Molotov","Smoke Grenade"]')
    assert counts == dict(w3=1, flash=2, fire=1, smoke=1)
    assert inventory_counts('["Incendiary Grenade","High Explosive Grenade","Decoy Grenade"]') == {
        'he': 1, 'fire': 1, 'decoy': 1}


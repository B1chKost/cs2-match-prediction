import pytest

from scripts.early_decomposition import branch_average, chronological_split
import pandas as pd

pytestmark = pytest.mark.fast


def test_branches_use_both_possible_outcomes_and_swap():
    p = branch_average(.7, .8, .3)
    assert p == pytest.approx(.65)
    assert p + branch_average(.3, .7, .2) == pytest.approx(1)
    assert branch_average(0, .8, .3) == .3
    with pytest.raises(ValueError):
        branch_average(float('nan'), .8, .3)


def test_whole_series_and_embargo():
    rows = pd.DataFrame({'series': [1, 2, 2, 3, 4],
                         'date': pd.to_datetime(['2026-04-11', '2026-04-11', '2026-04-13',
                                                 '2026-04-12', '2026-04-13'], utc=True)})
    train, evaluation = chronological_split(rows)
    assert train.series.tolist() == [1]
    assert evaluation.series.tolist() == [4]


def test_first_kill_observation_excludes_ambiguous_or_prior_deaths():
    from scripts.early_decomposition_events import opening
    teams = {'1': 3, '2': 2}
    kill = dict(tick=150, killer_steamid='1', victim_steamid='2')
    death = dict(tick=150, steamid='2')
    assert opening([kill], [death], teams, 100, 500) == (1, 50)
    for deaths in ([death, dict(tick=140, steamid='1')], [death, death], []):
        with pytest.raises(ValueError):
            opening([kill], deaths, teams, 100, 500)

from dataclasses import replace
from datetime import UTC, datetime, timedelta
import pickle

import numpy as np
import pytest

pytestmark = pytest.mark.fast
DAY = datetime(2026, 4, 1, tzinfo=UTC)


def archive_row(winners=(1, 2, 1)):
    return dict(id=40, opponents=[{'type': 'Team', 'opponent': {'id': t}} for t in (1, 2)],
                status='finished', match_type='best_of', number_of_games=3, draw=False,
                forfeit=False, game_advantage=None, winner_id=1, winner_type='Team',
                begin_at=DAY.isoformat(), end_at=(DAY + timedelta(hours=1)).isoformat(),
                modified_at=(DAY + timedelta(hours=2)).isoformat(),
                results=[{'team_id': t, 'score': winners.count(t)} for t in (2, 1)],
                games=[dict(id=100+i, match_id=40, position=i+1, status='finished',
                            finished=True, forfeit=False, winner={'type': 'Team', 'id': t})
                       for i, t in enumerate(winners)])


def test_scoreline_admission_uses_team_ids_final_map_and_source_clock():
    from scripts.series_scoreline import parse_result

    row = archive_row()
    result = parse_result(row)
    assert (result.wins_a, result.wins_b) == (2, 1)
    assert result.available == DAY + timedelta(hours=2)
    late_map = dict(row['games'][-1], end_at=(DAY+timedelta(hours=3)).isoformat())
    assert parse_result(dict(row, games=[*row['games'][:-1], late_map])).available == DAY+timedelta(hours=3)
    assert parse_result(dict(row, modified_at=DAY.isoformat())).available == result.end
    for changes in (dict(number_of_games=5), dict(forfeit=True), dict(game_advantage=1),
                    dict(results=[row['results'][0]] * 2), dict(winner_id=2),
                    dict(games=row['games'][:-1]), dict(modified_at='2026-04-01'),
                    dict(games=[dict(row['games'][0], forfeit=True), *row['games'][1:]])):
        with pytest.raises(ValueError):
            parse_result(dict(row, **changes))
    with pytest.raises(ValueError):
        parse_result(archive_row((1, 1, 2)))


@pytest.mark.parametrize('bo', [1, 3, 5])
def test_pair_filter_uncertainty_symmetry_aging_and_serialization(bo):
    from scripts.series_scoreline import PairFilter, parse_result

    at = DAY + timedelta(days=1)
    model = PairFilter(1., 90., scoreline=True)
    assert model.probability(1, 2, bo, DAY) == pytest.approx(.5)
    model.update(parse_result(archive_row((1, 1))))
    p = model.probability(1, 2, bo, at)
    assert .5 < p < 1
    assert model.probability(2, 1, bo, at) == pytest.approx(1-p, abs=1e-13)
    assert .5 < model.probability(1, 2, bo, at+timedelta(days=180)) < p
    assert pickle.loads(pickle.dumps(model)).probability(1, 2, bo, at) == p
    with pytest.raises(ValueError):
        model.probability(1, 2, 2, at)
    for invalid in (np.nan, np.inf, 0):
        with pytest.raises(ValueError):
            PairFilter(invalid, 90., scoreline=True)


def test_score_likelihood_distinguishes_sweep_with_matched_binary_control():
    from scripts.series_scoreline import PairFilter, parse_result

    def forecast(row, scoreline):
        model = PairFilter(1., 90., scoreline=scoreline)
        model.update(parse_result(row))
        return model.probability(1, 2, 3, DAY+timedelta(days=1))

    sweep, close = archive_row((1, 1)), archive_row((1, 2, 1))
    assert forecast(sweep, False) == forecast(close, False)
    assert forecast(sweep, True) > forecast(close, True)
    single = dict(archive_row((1,)), number_of_games=1)
    assert forecast(single, True) == pytest.approx(forecast(single, False), abs=1e-13)


def test_replay_excludes_same_time_future_and_keeps_cold_fallback():
    from scripts.series_scoreline import Decision, candidate_probability, parse_result, replay

    obs = parse_result(archive_row())
    now = Decision(101, 1, 2, 3, obs.available)
    later = replace(now, at=now.at+timedelta(seconds=1))
    delayed = replace(obs, match_id=41, available=now.at+timedelta(days=1))
    before = replay([obs], [now, later], 1., 90.)
    assert replay([obs, delayed], [now, later], 1., 90.) == before
    assert before[now].score == pytest.approx(.5)
    assert before[now].latest is None and before[later].latest == obs.available
    assert before[later].score > .5 and before[later].support == 1
    assert candidate_probability(.6, .55, before[now]) == .6
    assert candidate_probability(.6, .55, before[later]) == pytest.approx(.6+(before[later].score-.55)/4)
    with pytest.raises(ValueError, match='own result'):
        replay([obs], [replace(later, match_id=obs.match_id)], 1., 90.)


def test_tuning_does_not_see_results_released_after_its_boundary():
    from scripts.series_scoreline import parse_result, select_parameters

    first = parse_result(archive_row())
    stop = DAY+timedelta(days=2)
    delayed = replace(first, match_id=55, start=DAY+timedelta(days=1),
                      end=stop-timedelta(hours=1), available=stop)
    grid = [(1., 90.), (.5, 30.)]
    selected, table = select_parameters([first], {40, 55}, DAY, stop, grid)
    assert (selected, table) == select_parameters([first, delayed], {40, 55}, DAY, stop, grid)
    assert all(row['n'] == 1 for row in table)


def test_archive_first_unambiguous_release_and_conflicting_revisions():
    from reports.series_scoreline_20261127_v1.run_experiment import resolve_versions
    from scripts.series_scoreline import parse_result

    row = parse_result(archive_row())
    other = replace(row, wins_b=0)
    later = replace(other, available=row.available+timedelta(days=1))
    results, audit = resolve_versions([row, row, later])
    assert results == [row] and audit['later_conflicting_matches'] == 1
    results, audit = resolve_versions([row, other, later])
    assert results == [later] and audit['ambiguous_release_times'] == 1


def test_book_cutoff_and_price_alignment_use_earliest_start_and_both_prices():
    from reports.series_scoreline_20261127_v1.run_experiment import named_quote
    t = dict(start='2026-04-01T12:00Z', provider_start='2026-04-01T11:45Z',
             reverse=True, a='Alpha', b='Beta')
    cutoff = DAY+timedelta(hours=11, minutes=15)
    def events(price):
        return {'players': {'0': [
            dict(createdAt=(cutoff-timedelta(minutes=4)).isoformat(), price=price, active=True),
            dict(createdAt=(cutoff+timedelta(seconds=1)).isoformat(), price=9., active=True)]}}
    market = {'171': {'outcomes': {'171': events(1.5), '172': events(3.)}}}
    quote = named_quote(t, market, 'Alpha', 'Beta', DAY+timedelta(hours=12))
    assert quote['at'] == cutoff and quote['book'] == pytest.approx(1/3)
    swapped = named_quote(t, market, 'Beta', 'Alpha', DAY+timedelta(hours=12))
    assert swapped['book'] == pytest.approx(1-quote['book'])
    market['171']['outcomes']['172']['players']['0'][0]['active'] = False
    assert named_quote(t, market, 'Alpha', 'Beta', DAY+timedelta(hours=12)) is None

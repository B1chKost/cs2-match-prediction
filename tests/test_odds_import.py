import csv
import io

import pytest

from app.odds_import import parse_quote_csv, quote_template

pytestmark = pytest.mark.fast

CONTEXT = dict(match_id='pandascore:123', team_a='Alpha', team_b='Beta', best_of=3,
               as_of='2026-11-17T12:00Z', start='2026-11-17T14:00Z')


def content(**changes):
    row = dict(match_id='pandascore:123', market='series_winner', best_of=3,
               team_a='Alpha', team_b='Beta', odds_a=1.8, odds_b=2.1,
               bookmaker='Manual Book', captured_at='2026-11-17T11:55Z')
    row.update(changes)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=row)
    writer.writeheader()
    writer.writerow(row)
    return output.getvalue()


def test_import_preserves_source_time_and_aligns_reversed_teams():
    quote = parse_quote_csv(content(team_a='Beta', team_b='Alpha').encode('utf-8-sig'), **CONTEXT)
    assert quote['odds_a'] == 2.1 and quote['odds_b'] == 1.8
    assert quote['bookmaker'] == 'Manual Book'
    assert quote['captured_at'] == '2026-11-17T11:55:00+00:00'


@pytest.mark.parametrize('changes', [
    dict(match_id='pandascore:456'), dict(team_b='Other'), dict(market='map_winner'),
    dict(best_of=1), dict(odds_a='nan'), dict(odds_b='inf'), dict(odds_a=1),
    dict(bookmaker=''), dict(captured_at='2026-11-17T12:01Z'),
    dict(captured_at='2026-11-17T11:55'),
])
def test_import_rejects_wrong_identity_market_format_prices_and_time(changes):
    with pytest.raises(ValueError):
        parse_quote_csv(content(**changes), **CONTEXT)


def test_ambiguous_duplicate_and_past_target_cannot_be_imported():
    text = content()
    with pytest.raises(ValueError):
        parse_quote_csv(text + text.splitlines()[1] + '\n', **CONTEXT)
    with pytest.raises(ValueError):
        parse_quote_csv(text, **{**CONTEXT, 'start': '2026-11-17T11:00Z'})


def test_template_quotes_names_and_has_no_invented_price_or_timestamp():
    rows = list(csv.DictReader(io.StringIO(quote_template('pandascore:123', 'Alpha, Gaming', 'Beta', 3))))
    assert len(rows) == 1 and rows[0]['team_a'] == 'Alpha, Gaming'
    assert rows[0]['market'] == 'series_winner' and rows[0]['match_id'] == 'pandascore:123'
    assert rows[0]['odds_a'] == rows[0]['odds_b'] == rows[0]['captured_at'] == ''

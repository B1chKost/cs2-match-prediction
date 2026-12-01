"""Manual bookmaker CSV contract for one selected upcoming series."""
import csv
import io
import math

import pandas as pd

FIELDS = ('match_id', 'market', 'best_of', 'team_a', 'team_b', 'odds_a', 'odds_b', 'bookmaker', 'captured_at')


def quote_template(match_id, team_a, team_b, best_of):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerow(dict(match_id=match_id, market='series_winner', best_of=best_of or '', team_a=team_a, team_b=team_b))
    return output.getvalue()


def parse_quote_csv(content, *, match_id, team_a, team_b, best_of, as_of, start):
    if len(content) > 100_000:
        raise ValueError('CSV должен быть не больше 100 KB')
    try:
        text = content.decode('utf-8-sig') if isinstance(content, bytes) else content.lstrip('\ufeff')
        reader = csv.DictReader(io.StringIO(text), strict=True)
        if reader.fieldnames != list(FIELDS):
            raise ValueError('Используйте заголовок из CSV-шаблона и разделитель-запятую')
        rows = list(reader)
    except (UnicodeError, csv.Error) as exc:
        raise ValueError('Нужен CSV в UTF-8 с разделителем-запятой') from exc
    if len(rows) > 500 or any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError('Неполные строки CSV или больше 500 строк')
    matches = [r for r in rows if r['match_id'].strip() == str(match_id)]
    if len(matches) != 1:
        raise ValueError('Нужна ровно одна строка для выбранного match_id')
    row = {k: v.strip() for k, v in matches[0].items()}
    if row['market'] != 'series_winner' or best_of not in (1, 3, 5) or row['best_of'] != str(best_of):
        raise ValueError('Нужен рынок series_winner с BO выбранного матча')
    expected = (team_a.strip().casefold(), team_b.strip().casefold())
    actual = (row['team_a'].casefold(), row['team_b'].casefold())
    if expected[0] == expected[1] or actual not in (expected, expected[::-1]):
        raise ValueError('Команды CSV не совпадают с выбранным матчем')
    try:
        a, b = float(row['odds_a']), float(row['odds_b'])
    except ValueError as exc:
        raise ValueError('Коэффициенты должны быть числами с десятичной точкой') from exc
    if not all(math.isfinite(p) and p > 1 for p in (a, b)):
        raise ValueError('Коэффициенты должны быть конечными числами больше 1')
    if not row['bookmaker']:
        raise ValueError('Укажите букмекера')
    try:
        seen, now, begins = map(pd.Timestamp, (row['captured_at'], as_of, start))
    except (ValueError, TypeError) as exc:
        raise ValueError('Неверное время фиксации коэффициентов') from exc
    if any(pd.isna(t) or t.tzinfo is None for t in (seen, now, begins)) or not seen <= now < begins:
        raise ValueError('Время с часовым поясом должно быть не позже сейчас и до будущего матча')
    if actual == expected[::-1]:
        a, b = b, a
    return dict(odds_a=a, odds_b=b, bookmaker=row['bookmaker'], captured_at=seen.tz_convert('UTC').isoformat())

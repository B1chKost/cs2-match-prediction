"""Generate explicitly synthetic fixtures relative to today; never real results."""
import csv
import random
from pathlib import Path
import pandas as pd


def generate(path="examples/demo.csv", count=480):
    rng = random.Random(42)
    now = pd.Timestamp.now(tz="UTC").floor("D")
    start = now - pd.DateOffset(months=6)
    rows = []
    for i in range(count + 6):
        a, b = rng.sample(range(8), 2)
        date = start + (now-start) * (i / count) if i < count else now + pd.Timedelta(days=i-count+2)
        finished = i < count
        winner = a if rng.random() < 1/(1+10**((b-a)/8)) else b
        rows.append(dict(id=f"demo-{i}", team_a_id=f"demo-team-{a}", team_a_name=f"DEMO Team {a}",
                         team_b_id=f"demo-team-{b}", team_b_name=f"DEMO Team {b}",
                         start=date.isoformat(), end=(date+pd.Timedelta(hours=2)).isoformat() if finished else "",
                         status="finished" if finished else "not_started", winner_id=f"demo-team-{winner}" if finished else "", best_of=[1,3,5][i%3], demo="true",
                         tournament_id=f"demo-tournament-{i%3}", tournament_name=f"DEMO Tournament {i%3}", tournament_tier=["S", "A", "B"][i%3]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path

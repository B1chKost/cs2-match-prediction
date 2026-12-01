import pandas as pd
from sqlalchemy import select

from cs2_predictor.db import Match, Team, Tournament
from .models import DemoFile, DemoMatchLink, MatchMap, ParserRun


def coverage_report(session):
    now = pd.Timestamp.now(tz="UTC")
    demos = list(session.scalars(select(DemoFile)))
    all_maps = list(session.scalars(select(MatchMap)))
    maps = [m for m in all_maps if m.status == "finished"]
    links = list(session.scalars(select(DemoMatchLink)))
    confirmed = {link.match_map_id for link in links if link.status == "confirmed"}
    match_lookup = {m.id: m for m in session.scalars(select(Match))}
    tournament_lookup = {t.id: t for t in session.scalars(select(Tournament))}
    team_lookup = {t.id: t for t in session.scalars(select(Team))}
    grouped = {"tournaments": {}, "tiers": {}, "months": {}, "teams": {}}
    matched_matches = set()
    for slot in maps:
        match = match_lookup[slot.match_id]
        if match.demo:
            continue
        tournament = tournament_lookup.get(match.tournament_id)
        tier = tournament.tier if tournament else None
        tier = "Tier-1" if tier in {"S", "A"} else "Tier-2" if tier == "B" else "other/unknown"
        keys = {"tournaments": [f"{tournament.source_key} | {tournament.name}" if tournament else "unknown"],
                "tiers": [tier], "months": [match.start[:7]],
                "teams": [f"{team_lookup[t].source_key} | {team_lookup[t].name}" for t in (match.team_a, match.team_b)]}
        for group, values in keys.items():
            for key in values:
                bucket = grouped[group].setdefault(key, {"known_maps": 0, "with_demo": 0})
                bucket["known_maps"] += 1
                bucket["with_demo"] += int(slot.id in confirmed)
        if slot.id in confirmed:
            matched_matches.add(match.id)
    dates = [pd.Timestamp(d.played_at) for d in demos if d.played_at]
    runs = list(session.scalars(select(ParserRun).where(ParserRun.status == "success")))
    report = {"generated_at": now.isoformat(), "indexed_files": len(demos),
              "distinct_source_map_slots": len({(d.source_id, d.source_series_id or d.source_path, d.map_number) for d in demos}),
              "downloaded_files": sum(d.status == "downloaded" for d in demos),
              "parsed_files": len({r.demo_file_id for r in runs}), "matched_matches": len(matched_matches),
              "known_pandascore_maps": len(maps), "other_status_map_slots": len(all_maps)-len(maps),
              "matched_maps": sum(m.id in confirmed for m in maps), "missing_known_maps": sum(m.id not in confirmed for m in maps),
              "needs_review": sum(link.status == "needs_review" for link in links),
              "map_date_min": min(dates).isoformat() if dates else None, "map_date_max": max(dates).isoformat() if dates else None,
              "recent_90d_files": sum(now-pd.Timedelta(days=90) <= d <= now for d in dates),
              "recent_180d_files": sum(now-pd.Timedelta(days=180) <= d <= now for d in dates),
              "matched_tier12_maps": sum(v["with_demo"] for k,v in grouped["tiers"].items() if k in {"Tier-1", "Tier-2"}),
              "indexed_tier12_maps": None,
              "tier_note": "Source tier is unverified until linked to PandaScore; file counts are not necessarily complete maps (multipart demos)",
              "denominator_note": "Only finished observed PandaScore game IDs, not best_of maximum; other statuses reported separately", **grouped}
    return report

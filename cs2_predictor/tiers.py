"""One tier policy for fitting, feature histories and Dashboard counts."""
import pandas as pd
from sqlalchemy import select

from .db import Match, RawMatch, Tournament

ALLOWED_TIERS = ("S", "A", "B")
TIER_POLICY = "tournament-SAB-v1"


def normalize_tier(value):
    value = str(value or "").strip().upper()
    return value if value in {"S", "A", "B", "C", "D"} else None


def tournament_fields(row, source):
    if source == "pandascore":
        tournament = row.get("tournament") or {}
        return {"id": tournament.get("id") or row.get("tournament_id"),
                "name": tournament.get("name"),
                "tier": tournament.get("tier") or row.get("tier"),
                "tier_present": "tier" in tournament or "tier" in row}
    return {"id": row.get("tournament_id"), "name": row.get("tournament_name"),
            "tier": row.get("tournament_tier"), "tier_present": "tournament_tier" in row}


def upsert_tournament(session, fields, namespace):
    if not fields.get("id"):
        return None
    key = f"{namespace}:{fields['id']}"
    tournament = session.scalar(select(Tournament).where(Tournament.source_key == key))
    if tournament is None:
        tournament = Tournament(source_key=key, name=fields.get("name") or str(fields["id"]), tier=normalize_tier(fields.get("tier")))
        session.add(tournament)
    else:
        if fields.get("name"):
            tournament.name = fields["name"]
        # An omitted tier is not evidence that a previously known tier changed.
        if fields.get("tier_present", fields.get("tier") is not None):
            tournament.tier = normalize_tier(fields["tier"])
    session.flush()
    from .tier_history import record_observation
    record_observation(session,tournament,fields,namespace)
    return tournament.id


def backfill_tournaments(session):
    """Recover only observed metadata from the latest raw version, without API calls."""
    seen, latest = set(), []
    for raw in session.scalars(select(RawMatch).order_by(RawMatch.id.desc())):
        if raw.source_key in seen:
            continue
        seen.add(raw.source_key)
        latest.append(raw)
    for raw in reversed(latest):
        match = session.scalar(select(Match).where(Match.source_key == raw.source_key))
        if match is None:
            continue
        source = "pandascore" if raw.source_key.startswith("pandascore:") else "csv"
        namespace = raw.source_key[:-(len(str(raw.payload.get("id"))) + 1)]
        match.tournament_id = upsert_tournament(session, tournament_fields(raw.payload, source), namespace)
    session.commit()


def eligible_matches(session, demo=False, *, as_of=None):
    if as_of is not None:
        from .tier_history import eligible_as_of
        return eligible_as_of(session,demo,as_of,ALLOWED_TIERS)
    # Retrospective/current-tier compatibility path. Kept unchanged for Elo/v1.
    return list(session.scalars(select(Match).join(Tournament).where(Match.demo == demo, Tournament.tier.in_(ALLOWED_TIERS))))


def training_ready(match, cutoff):
    return bool(match.status == "finished" and match.end and match.winner in (match.team_a, match.team_b)
                and pd.Timestamp(match.end) < cutoff)


def tier_summary(session, demo=False, months=6):
    now = pd.Timestamp.now(tz="UTC")
    since = now - pd.DateOffset(months=months)
    counts = {tier: 0 for tier in ("S", "A", "B", "C", "D", "unknown")}
    ready = 0
    for match, tier in session.execute(select(Match, Tournament.tier).outerjoin(Tournament).where(Match.demo == demo)):
        counts[tier if tier in counts else "unknown"] += 1
        if tier in ALLOWED_TIERS and training_ready(match, now) and pd.Timestamp(match.start) >= since:
            ready += 1
    return {"counts": counts, "tier_1": counts["S"] + counts["A"], "tier_2": counts["B"], "training_ready": ready}

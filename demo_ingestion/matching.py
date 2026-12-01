from sqlalchemy import select

from cs2_predictor.db import Match, RawMatch, utcnow
from .models import DemoFile, DemoMatchLink, MatchMap


def sync_match_maps(session):
    """Read game IDs already present in PandaScore raw JSON. No paid game requests."""
    seen, count = set(), 0
    for raw in session.scalars(select(RawMatch).where(RawMatch.source_key.like("pandascore:%")).order_by(RawMatch.id.desc())):
        if raw.source_key in seen:
            continue
        seen.add(raw.source_key)
        match = session.scalar(select(Match).where(Match.source_key == raw.source_key))
        if match is None:
            continue
        for game in raw.payload.get("games", []):
            if not game.get("id") or not game.get("position"):
                continue
            slot = session.scalar(select(MatchMap).filter_by(match_id=match.id, map_number=game["position"]))
            if slot is None:
                slot = MatchMap(match_id=match.id, map_number=game["position"], source_key=f"pandascore:game:{game['id']}")
                session.add(slot)
                count += 1
            slot.status, slot.begin_at, slot.end_at = game.get("status"), game.get("begin_at"), game.get("end_at")
            slot.map_name = (game.get("map") or {}).get("name")
            slot.metadata_json = game
    session.commit()
    return {"maps_added": count}


def link_demo(session, demo_id, map_id, evidence, reviewer, manual=True):
    """Explicit reviewed crosswalk; never fuzzy-join names or infer an ID."""
    demo, slot = session.get(DemoFile, demo_id), session.get(MatchMap, map_id)
    if demo is None or slot is None:
        raise ValueError("Unknown demo or PandaScore map ID")
    if not evidence.strip() or not reviewer.strip():
        raise ValueError("Documented evidence and reviewer required")
    if demo.map_number and demo.map_number != slot.map_number:
        raise ValueError("Map position mismatch")
    if demo.map_name and slot.map_name and demo.map_name != slot.map_name:
        raise ValueError("Map name mismatch")
    link = session.scalar(select(DemoMatchLink).where(DemoMatchLink.demo_file_id == demo.id))
    if link is None:
        link = DemoMatchLink(demo_file_id=demo.id)
        session.add(link)
    if link.status == "confirmed" and link.match_map_id != map_id:
        raise ValueError("Already confirmed to another map; review before changing")
    if not manual:
        raise ValueError("Automatic linking requires an authoritative source-ID adapter; not available for audited sources")
    link.status, link.match_map_id, link.method = "confirmed", slot.id, "manual-reviewed-crosswalk"
    link.evidence, link.reviewed_at = {"evidence": evidence, "reviewer": reviewer}, utcnow()
    session.commit()
    return link

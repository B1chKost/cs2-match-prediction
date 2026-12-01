"""Opt-in immutable local tier observations. No implicit production migration.

    install_tier_history(engine) is an explicit schema operation, never called
    by database(), reads, forecasts or import_rows(). No historical backfill.
"""
import pandas as pd
from sqlalchemy import JSON,Column,ForeignKey,Integer,String,CheckConstraint,inspect,select,text
from sqlalchemy.orm import declarative_base
from .db import Tournament,Match,utcnow

TierBase=declarative_base()
TABLE='tournament_tier_snapshots'
TIER_HISTORY_POLICY='tournament-SAB-asof-v2'


class TierHistoryUnavailable(ValueError):
    pass


class TournamentTierSnapshot(TierBase):
    __tablename__=TABLE
    __table_args__=(CheckConstraint('available_at >= observed_at',name='tier_availability_order'),)
    id=Column(Integer,primary_key=True)
    tournament_id=Column(Integer,ForeignKey(Tournament.id),nullable=False,index=True)
    tier=Column(String)
    observed_at=Column(String,nullable=False)
    available_at=Column(String,nullable=False,index=True)
    source_namespace=Column(String,nullable=False)
    provenance=Column(String,nullable=False,default='local-observation')
    evidence=Column(JSON,nullable=False,default=dict)


def install_tier_history(engine):
    """Explicit opt-in for a chosen DB; adds no observations or fake dates."""
    if not inspect(engine).has_table('tournaments'):
        raise ValueError('Install the normalized tournament schema first')
    TierBase.metadata.create_all(engine)
    with engine.begin() as connection:
        for action in ('UPDATE','DELETE'):
            connection.execute(text(f'''CREATE TRIGGER IF NOT EXISTS tier_history_no_{action.lower()}
                BEFORE {action} ON {TABLE} BEGIN
                SELECT RAISE(ABORT,'tier history is immutable'); END'''))


def installed(session):
    return inspect(session.connection()).has_table(TABLE)


def record_observation(session,tournament,fields,namespace):
    if not installed(session) or not fields.get('tier_present',fields.get('tier') is not None):
        return
    previous=session.scalar(select(TournamentTierSnapshot).where(
        TournamentTierSnapshot.tournament_id==tournament.id).order_by(TournamentTierSnapshot.id.desc()))
    if previous is not None and previous.tier==tournament.tier:
        return
    # Actual local observation time only; never match.start/end/provider modified_at.
    now=pd.Timestamp(utcnow())
    if now.tzinfo is None:
        raise ValueError('Observation clock requires timezone')
    at=now.tz_convert('UTC').isoformat()
    if previous is not None and previous.available_at>at:
        raise ValueError('Tier observation clock moved backwards')
    session.add(TournamentTierSnapshot(tournament_id=tournament.id,tier=tournament.tier,
                observed_at=at,available_at=at,source_namespace=namespace,
                provenance='local-observation',evidence=dict(tournament_source_key=tournament.source_key,
                     supplied_tier=fields.get('tier'),raw_payload_hash=fields.get('raw_payload_hash'))))
    session.flush()


def eligible_as_of(session,demo,as_of,allowed_tiers):
    at=pd.Timestamp(as_of)
    if pd.isna(at) or at.tzinfo is None:
        raise ValueError('Tier as_of requires timezone')
    if not installed(session):
        raise TierHistoryUnavailable('Historical tier observations unavailable; explicit schema activation required')
    cutoff=at.tz_convert('UTC').isoformat()
    snapshots=session.scalars(select(TournamentTierSnapshot).where(
        TournamentTierSnapshot.available_at<cutoff).order_by(TournamentTierSnapshot.available_at.desc(),TournamentTierSnapshot.id.desc()))
    latest={}
    for snapshot in snapshots:
        latest.setdefault(snapshot.tournament_id,snapshot)
    eligible_ids=[k for k,v in latest.items() if v.tier in allowed_tiers]
    return list(session.scalars(select(Match).where(Match.demo==demo,Match.tournament_id.in_(eligible_ids))))

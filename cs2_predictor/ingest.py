"""Fixtures/results only: no paid stats or live endpoints."""
import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import pandas as pd
import requests
from sqlalchemy import select

from .db import DataImport, Match, RawMatch, Team, utcnow
from .tiers import normalize_tier, tournament_fields, upsert_tournament


def timestamp(value):
    t = pd.Timestamp(value)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("Timestamp must include timezone")
    return t.tz_convert("UTC").isoformat()


def normalize(row, source):
    if source == "pandascore":
        opponents = row.get("opponents", [])
        if len(opponents) != 2 or any(o.get("type") != "Team" for o in opponents):
            raise ValueError("Need two identified teams")
        a, b = [o["opponent"] for o in opponents]
        row = dict(id=row["id"], team_a_id=a["id"], team_a_name=a["name"],
                    team_b_id=b["id"], team_b_name=b["name"],
                    start=row.get("begin_at") or row.get("scheduled_at"),
                    end=row.get("end_at"), status=row["status"],
                    winner_id=(row.get("winner") or {}).get("id") or row.get("winner_id"),
                    best_of=row.get("number_of_games"))
    # Contradictory source data is quarantined, never silently converted into a
    # legitimate result or used to overwrite an existing normalized match.
    if row.get('status') == 'not_started' and (row.get('winner_id') or row.get('end')):
        raise ValueError('not_started match cannot contain winner/end; raw input quarantined')
    return dict(row)


def import_rows(session, rows, source="csv", demo=False, tournament_loader=None):
    namespace = ("demo:" if demo else "") + source
    report = dict(received=0, loaded=0, updated=0, unchanged=0, discarded=0, incomplete=0, errors=[], tier_errors=[])
    for index, raw in enumerate(rows):
        report["received"] += 1
        try:
            # Save even rejected input, deduplicated by source ID and content hash.
            encoded = json.dumps(raw, sort_keys=True, default=str)
            digest = hashlib.sha256(encoded.encode()).hexdigest()
            key = f"{namespace}:{raw.get('id', 'invalid-' + digest)}"
            if not session.scalar(select(RawMatch).filter_by(source_key=key, payload_hash=digest)):
                session.add(RawMatch(source_key=key, payload_hash=digest, payload=raw))
                session.flush()
            row = normalize(raw, source)
            marked_demo = str(row.get("demo", "")).lower() in {"true", "1", "yes"}
            known_demo = any(str(row.get(f"team_{s}_id", "")).startswith("demo-") for s in ("a", "b"))
            if (marked_demo or known_demo) and not demo:
                raise ValueError("Synthetic demo rows require --demo; cannot import as real")
            if not row.get("id"):
                raise ValueError("Missing stable match ID")
            start = timestamp(row.get("start"))
            end = timestamp(row["end"]) if row.get("end") else None
            status = row.get("status")
            if status not in {"finished", "not_started", "running", "canceled", "postponed"}:
                raise ValueError("Unknown status")
            ids = [str(row.get(f"team_{side}_id") or "") for side in ("a", "b")]
            if not all(ids) or ids[0] == ids[1]:
                raise ValueError("Invalid stable team IDs")
            winner = str(row.get("winner_id") or "")
            if winner and winner not in ids:
                raise ValueError("Winner is not an opponent")
            if end and end < start:
                raise ValueError("End precedes start")
            bo = int(row["best_of"]) if row.get("best_of") else None
            if bo not in (None, 1, 3, 5):
                bo = None
            if status == "finished" and (not winner or not end):
                report["incomplete"] += 1
            elif bo is None:
                report["incomplete"] += 1
            teams = []
            for side, stable_id in zip(("a", "b"), ids):
                team_key = f"{namespace}:{stable_id}"
                team = session.scalar(select(Team).filter_by(source_key=team_key))
                if team is None:
                    team = Team(source_key=team_key, name=row.get(f"team_{side}_name") or stable_id)
                    session.add(team)
                    session.flush()
                teams.append(team.id)
            fields = tournament_fields(raw, source)
            if source == "pandascore" and fields["id"] and normalize_tier(fields["tier"]) is None and tournament_loader:
                try:
                    detail = tournament_loader(fields["id"])
                    fields = {"id": fields["id"], "name": detail.get("name") or fields["name"], "tier": detail.get("tier"), "tier_present": True}
                except (RuntimeError, ValueError, requests.RequestException) as exc:
                    if len(report["tier_errors"]) < 100:
                        report["tier_errors"].append(f"tournament {fields['id']}: {exc}")
            fields['raw_payload_hash'] = digest
            tournament_id = upsert_tournament(session, fields, namespace)
            values = dict(team_a=teams[0], team_b=teams[1], start=start, end=end,
                          status=status, winner=teams[ids.index(winner)] if winner else None,
                          best_of=bo, demo=demo, tournament_id=tournament_id)
            match = session.scalar(select(Match).filter_by(source_key=key))
            if match is None:
                session.add(Match(source_key=key, **values))
                report["loaded"] += 1
            elif any(getattr(match, k) != v for k, v in values.items()):
                for k, v in values.items():
                    setattr(match, k, v)
                match.updated_at = utcnow()
                report["updated"] += 1
            else:
                report["unchanged"] += 1
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            report["discarded"] += 1
            if len(report["errors"]) < 100:
                report["errors"].append(f"row {index}: {exc}")
    session.add(DataImport(source=namespace, report=report))
    session.commit()
    settle(session)
    return report


def import_csv(session, path, demo=False, source="csv"):
    if source == "pandascore" or source.startswith("demo:") or not source.strip():
        raise ValueError("CSV source must have its own namespace")
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "team_a_id", "team_b_id", "team_a_name", "team_b_name", "start", "end", "status", "winner_id", "best_of"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Required CSV columns: {sorted(required)}")
        return import_rows(session, reader, source, demo)


def settle(session):
    from .db import Prediction
    for prediction, match in session.execute(select(Prediction, Match).join(Match, Prediction.match_id == Match.id).where(Match.status == "finished", Match.winner.is_not(None))):
        prediction.outcome = int(match.winner == match.team_a)
        prediction.settled_at = utcnow()
    session.commit()


class PandaScore:
    def __init__(self, token=None, http=None, sleep=time.sleep):
        self.token = token or os.getenv("PANDASCORE_TOKEN")
        if not self.token:
            raise ValueError("Set PANDASCORE_TOKEN in .env; or import demo CSV")
        self.http = http or requests.Session()
        self.sleep = sleep
        self.tournament_cache = {}

    def request(self, path, params=None):
        for attempt in range(6):
            try:
                response = self.http.get("https://api.pandascore.co/" + path,
                                         headers={"Authorization": f"Bearer {self.token}"},
                                         params=params or {}, timeout=(10, 60))
            except requests.RequestException:
                if attempt == 5:
                    raise RuntimeError("PandaScore network error (retries exhausted)") from None
                self.sleep(2 ** attempt)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 5:
                    raise RuntimeError(f"PandaScore HTTP {response.status_code}: retries exhausted")
                retry = response.headers.get("Retry-After", str(2 ** attempt))
                try:
                    delay = float(retry)
                except ValueError:
                    delay = (parsedate_to_datetime(retry) - datetime.now(timezone.utc)).total_seconds()
                if delay > 300:
                    raise RuntimeError(f"Rate limited; retry sync in {delay:.0f} seconds")
                self.sleep(max(0, delay))
                continue
            if response.status_code >= 400:
                raise RuntimeError(f"PandaScore HTTP {response.status_code}; check token and plan access")
            return response.json()

    def tournament(self, tournament_id):
        key = str(tournament_id)
        if not key.isdigit():
            raise ValueError("PandaScore tournament ID must be numeric")
        if key not in self.tournament_cache:
            try:
                payload = self.request(f"tournaments/{key}")
                if not isinstance(payload, dict) or str(payload.get("id")) != key:
                    raise ValueError("Invalid tournament response or mismatched ID")
                self.tournament_cache[key] = payload
            except (RuntimeError, ValueError, requests.RequestException) as exc:
                # Cache failures as well: avoid one forbidden request per match.
                self.tournament_cache[key] = exc
        result = self.tournament_cache[key]
        if isinstance(result, Exception):
            raise result
        return result

    def pages(self, endpoint, params):
        page = 1
        while True:
            payload = self.request("csgo/matches/" + endpoint, {**params, "page": page, "per_page": 100})
            if not isinstance(payload, list):
                raise ValueError("PandaScore returned non-list JSON")
            yield payload
            if len(payload) < 100:
                break
            page += 1
            self.sleep(0.5)


def sync(session, months=6, client=None, progress=None, full=False, overlap_days=2):
    if months < 1:
        raise ValueError("months must be positive")
    now = pd.Timestamp.now(tz="UTC")
    if overlap_days < 0:
        raise ValueError("overlap_days must be nonnegative")
    history_start = now - pd.DateOffset(months=months)
    since = history_start
    checkpoint = session.scalar(select(DataImport).where(DataImport.source == "pandascore-sync-success").order_by(DataImport.id.desc()))
    expanded = checkpoint is not None and history_start < pd.Timestamp(checkpoint.report["history_start"])
    mode = "full"
    if not full and not expanded:
        if checkpoint is not None:
            since = max(history_start, pd.Timestamp(checkpoint.report["cutoff"]) - pd.Timedelta(days=overlap_days))
            mode = "incremental"
        else:
            # Bootstrap old databases without a sync watermark. Use the newest
            # finished fixture, never max(upcoming.start) or last page-import time.
            latest = session.scalar(select(Match).where(Match.source_key.like("pandascore:%"), Match.status == "finished", Match.start <= now.isoformat()).order_by(Match.start.desc()))
            if latest is not None:
                since = max(history_start, pd.Timestamp(latest.start) - pd.Timedelta(days=overlap_days))
                mode = "incremental-legacy"
    # Earlier pending results can finish late, outside the overlap window.
    pending = list(session.scalars(select(Match).where(Match.source_key.like("pandascore:%"), Match.start >= history_start.isoformat(), Match.start < since.isoformat())))
    pending_ids = [m.source_key.split(":", 1)[1] for m in pending if m.status in {"not_started", "running", "postponed"} or (m.status == "finished" and (not m.end or not m.winner))]
    client = client or PandaScore()
    if hasattr(client, "tournament_cache"):
        client.tournament_cache.clear()
    reports = []
    try:
        if progress:
            progress(f"Sync mode={mode}; past since {since.isoformat()}; overlap={overlap_days} days; earlier pending={len(pending_ids)}")
        requests_to_make = [("past", {"range[begin_at]": f"{since.isoformat()},{now.isoformat()}", "sort": "begin_at"})]
        requests_to_make.extend(("past", {"filter[id]": ",".join(pending_ids[i:i+100]), "sort": "begin_at"}) for i in range(0, len(pending_ids), 100))
        requests_to_make.append(("upcoming", {"sort": "begin_at"}))
        for endpoint, params in requests_to_make:
            if progress:
                progress(f"Requesting {endpoint}: waiting for PandaScore (HTTP retries may take time)")
            for page, rows in enumerate(client.pages(endpoint, params), 1):
                if progress:
                    progress(f"{endpoint} page {page}: received {len(rows)} rows; importing")
                report = import_rows(session, rows, "pandascore", tournament_loader=client.tournament)
                reports.append(report)
                if progress:
                    progress(f"{endpoint} page {page}: new={report['loaded']}, updated={report['updated']}, unchanged={report['unchanged']}, rejected={report['discarded']}")
        # Advance only after every endpoint/page succeeded; use request start time
        # so matches finishing during a long sync are not skipped next time.
        covered_start = min(history_start, pd.Timestamp(checkpoint.report["history_start"])) if checkpoint else history_start
        session.add(DataImport(source="pandascore-sync-success", report={"cutoff": now.isoformat(), "history_start": covered_start.isoformat(), "since": since.isoformat(), "mode": mode, "overlap_days": overlap_days}))
        session.commit()
    except Exception as exc:
        session.add(DataImport(source="pandascore-error", report={"error": str(exc)}))
        session.commit()
        raise
    return reports

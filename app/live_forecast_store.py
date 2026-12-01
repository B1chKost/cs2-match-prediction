"""Durable snapshots of the series and map probabilities used to open a live match."""
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import sqlite3

import pandas as pd


def fixture_key(raw):
    start = pd.Timestamp(raw['begin_at']).tz_convert('UTC').isoformat()
    opponents = [entry['opponent']['id'] for entry in raw['opponents'] if entry.get('opponent')]
    if len(opponents) != 2 or opponents[0] == opponents[1]:
        raise ValueError('Для прогноза нужны две разные команды.')
    return json.dumps([raw['id'], start, opponents, raw['number_of_games']], separators=(',', ':'))


@contextmanager
def connection(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=120)) as db, db:
        db.execute('''CREATE TABLE IF NOT EXISTS forecasts (
            fixture TEXT NOT NULL, version TEXT NOT NULL, origin TEXT NOT NULL,
            as_of TEXT NOT NULL, created_at TEXT NOT NULL, payload TEXT NOT NULL,
            PRIMARY KEY (fixture, version, origin, as_of))''')
        yield db


def insert(db, key, version, origin, view):
    db.execute('INSERT INTO forecasts VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING',
               (key, version, origin, view['as_of'], datetime.now(timezone.utc).isoformat(),
                json.dumps(view, ensure_ascii=False, allow_nan=False, separators=(',', ':'))))


def save_prematch(path, raw, version, view):
    with connection(path) as db:
        insert(db, fixture_key(raw), version, 'prematch', view)


def save_live_snapshot(path, state):
    payload = json.dumps(state, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))
    with connection(path) as db:
        db.execute('''CREATE TABLE IF NOT EXISTS live_snapshots (
            digest TEXT PRIMARY KEY, created_at TEXT NOT NULL, payload TEXT NOT NULL)''')
        db.execute('INSERT INTO live_snapshots VALUES (?, ?, ?) ON CONFLICT DO NOTHING',
                   (sha256(payload.encode()).hexdigest(), datetime.now(timezone.utc).isoformat(), payload))


def cached_forecast(path, raw, version, calculate):
    key = fixture_key(raw)
    with connection(path) as db:
        def lookup():
            return db.execute('''SELECT payload FROM forecasts WHERE fixture=? AND version=?
                                 ORDER BY (origin='prematch') DESC, as_of DESC LIMIT 1''',
                              (key, version)).fetchone()
        row = lookup()
        if row:
            return json.loads(row[0])
        # Concurrent sessions requesting the same missing fixture compute it once.
        db.execute('BEGIN IMMEDIATE')
        row = lookup()
        if row:
            return json.loads(row[0])
        view = calculate()
        insert(db, key, version, 'live_start_reconstruction', view)
        return view

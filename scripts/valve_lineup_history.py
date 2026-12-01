"""Audit Valve's played rosters and build receipt-bound lineup context."""
import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re

from cs2_predictor.maps import name_key
from cs2_predictor.quality import aware

SOURCE = 'https://raw.githubusercontent.com/ValveSoftware/counter-strike_regional_standings/main/invitation/'
DETAIL_PATH = re.compile(r'([0-9]{4})/details/\1_[0-9]{2}_[0-9]{2}/[a-z0-9_.-]+\.md')
TEAM_ALIASES = {
    'teamfalcons': 'falcons', 'futesports': 'fut', 'betboomteam': 'betboom',
    'auroragaming': 'aurora', 'innercircleesports': 'innercircle',
    'betclic': 'apogeeesports', 'betclicapogeeesports': 'apogeeesports',
}


@dataclass(frozen=True)
class PlayedSide:
    match_number: int
    day: date
    opponent: str
    won: bool
    players: tuple[str, ...]


@dataclass(frozen=True)
class Detail:
    team: str
    ranked: tuple[str, ...]
    played: tuple[PlayedSide, ...]


def five(players):
    keys = frozenset(map(name_key, players))
    if len(players) != 5 or len(keys) != 5 or '' in keys:
        raise ValueError('Expected a roster of five distinct names')
    return keys


def parse_detail(text):
    team = re.search(r'^Team Name: (.+?)<br\s*/?>\s*$', text, re.MULTILINE)
    roster = re.search(r'^Roster: (.+?)<br\s*/?>\s*$', text, re.MULTILINE)
    if team is None or roster is None:
        raise ValueError('Missing Valve roster headers')
    ranked = tuple(p.strip() for p in roster[1].split(','))
    five(ranked)
    played = []
    numbers = set()
    for line in text.splitlines():
        row = [cell.strip() for cell in line.strip().strip('|').split('|')]
        if len(row) != 12 or not row[0].isdigit() or not row[1].isdigit():
            continue
        number = int(row[1])
        if number in numbers or not row[3] or row[4] not in ('W', 'L'):
            raise ValueError('Ambiguous Valve match row')
        players = tuple(p.strip() for p in row[11].split(','))
        five(players)
        played.append(PlayedSide(number, date.fromisoformat(row[2]), row[3], row[4] == 'W', players))
        numbers.add(number)
    if not played:
        raise ValueError('Missing Valve played-roster table')
    return Detail(team[1].strip(), ranked, tuple(played))


def team_key(name):
    key = name_key(name)
    return TEAM_ALIASES.get(key, key)


def link_page(page, series, names, observed_at):
    observed = aware(observed_at)
    own = team_key(page.team)
    lookup = {}
    for row in series:
        a, b = row['team_a'], row['team_b']
        if row['status'] != 'finished' or a == b or row['winner'] not in (a, b) or not row['end']:
            continue
        sides = [team_key(names.get(t, '')) for t in (a, b)]
        if not all(sides) or sides.count(own) != 1:
            continue
        index = sides.index(own)
        team_id = (a, b)[index]
        start, end = aware(row['start']), aware(row['end'])
        if start >= end or end >= observed:
            continue
        key = (start.date(), sides[1-index])
        candidates = lookup.setdefault(key, {})
        match_id = row['source_key']
        item = (team_id, start, end, row['winner'] == team_id)
        if match_id in candidates and item != candidates[match_id]:
            raise ValueError('Conflicting completed series in source')
        candidates[match_id] = item
    audit = Counter()
    output = []
    for row in page.played:
        candidates = lookup.get((row.day, team_key(row.opponent)), {})
        if len(candidates) != 1:
            audit['ambiguous' if candidates else 'unmatched'] += 1
            continue
        match_id, (team_id, start, end, win) = next(iter(candidates.items()))
        if win != row.won:
            audit['winner_conflict'] += 1
            continue
        output.append(dict(match_id=match_id, team_id=team_id, team=page.team, opponent=row.opponent,
                           start=start.isoformat(), ended_at=end.isoformat(), observed_at=observed.isoformat(),
                           players=list(row.players), valve_match_number=row.match_number))
        audit['linked'] += 1
    return output, dict(audit)


def roster_context(observations, team_id, target_match, lineup, as_of):
    cutoff = aware(as_of)
    requested = five(lineup)
    limit = cutoff - timedelta(days=90)
    known = {}
    for row in observations:
        key = row['match_id']
        if row['team_id'] != team_id or key == target_match:
            continue
        ended, seen = aware(row['ended_at']), aware(row['observed_at'])
        if not ended < seen < cutoff:
            continue
        players = five(row['players'])
        old = known.get(key)
        if old is None or seen > old[0]:
            known[key] = (seen, ended, players)
        elif seen == old[0] and old[1:] != (ended, players):
            raise ValueError('Conflicting rosters received at the same time')
    recent = [len(requested & players) for _, ended, players in known.values() if ended >= limit]
    last = max(known, key=lambda k: (known[k][1], k), default=None)
    return dict(series_90d=len(recent), same_five_90d=sum(n == 5 for n in recent),
                four_plus_90d=sum(n >= 4 for n in recent), last_match=last,
                retained_last=len(requested & known[last][2]) if last is not None else None,
                last_ended_at=known[last][1].isoformat() if last is not None else None)


def run(captures, inputs_file, output):
    inputs = json.loads(inputs_file.read_text(encoding='utf-8'))
    names = {row['id']: row['name'] for row in inputs['teams']}
    series = [*inputs['local'], *inputs['early']]
    observations, audit, latest = [], [], {}
    requested = json.loads((captures / 'requested.json').read_text(encoding='utf-8'))
    for snapshot, team_paths in sorted(requested.items()):
        for expected_team, relative in sorted(team_paths.items()):
            source_path = f'{snapshot[:4]}/{relative}'
            if not DETAIL_PATH.fullmatch(source_path) or relative.split('/')[1] != snapshot:
                raise ValueError('Unexpected Valve capture path')
            source = SOURCE + source_path
            path = captures / (relative + '.receipt.json')
            if not path.is_file():
                audit.append(dict(team=expected_team, snapshot=snapshot, source=source, error='missing_capture'))
                continue
            receipt = json.loads(path.read_text(encoding='utf-8'))
            if receipt['path'] != relative or receipt['url'] != source:
                raise ValueError('Unexpected Valve capture receipt')
            data = (captures / relative).read_bytes()
            if hashlib.sha256(data).hexdigest() != receipt['sha256']:
                raise ValueError('Valve capture checksum mismatch')
            try:
                page = parse_detail(data.decode('utf-8'))
            except ValueError as exc:
                audit.append(dict(team=expected_team, snapshot=snapshot, source=source, error=str(exc)))
                continue
            if team_key(page.team) != team_key(expected_team):
                raise ValueError('Valve team does not match its receipt')
            rows, counts = link_page(page, series, names, receipt['observed_at'])
            for row in rows:
                row.update(source=source, source_sha256=receipt['sha256'], snapshot=snapshot.replace('_', '-'))
            observations.extend(rows)
            audit.append(dict(team=page.team, ranked=page.ranked, snapshot=snapshot,
                              source=source, observed_at=receipt['observed_at'], rows=len(page.played), **counts))
            if rows:
                ids = {row['team_id'] for row in rows}
                if len(ids) == 1:
                    latest[page.team] = (snapshot, page.ranked, ids.pop())
    if not observations:
        raise ValueError('No corroborated Valve observations')
    now = datetime.now(timezone.utc)
    contexts = {team: dict(snapshot=snap, ranked=ranked, team_id=tid,
                          **roster_context(observations, tid, None, ranked, now))
                for team, (snap, ranked, tid) in sorted(latest.items())}
    output.mkdir(parents=True, exist_ok=False)
    for filename, payload in [('observations', observations), ('pages', audit),
                              ('context', dict(as_of=now.isoformat(), teams=contexts))]:
        (output / f'{filename}.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'{len(observations)} linked observations, {len(contexts)} current team contexts')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--captures', type=Path, required=True)
    cli.add_argument('--inputs', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    run(args.captures, args.inputs, args.output)

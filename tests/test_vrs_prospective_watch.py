import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from cs2_predictor.prospective import ImmutableJournal
from scripts.run_baseline_research import sha
from test_vrs_prospective import Scale,baseline,snapshots,WINDOW

pytestmark=pytest.mark.fast


@pytest.fixture
def live_fixture(tmp_path,monkeypatch):
    import scripts.vrs_prospective_watch as watch
    monkeypatch.setattr(watch,'ROOT',tmp_path)
    now=[pd.Timestamp('2026-11-19T11:30:02Z')]
    study=tmp_path/'study';study.mkdir()
    source=tmp_path/'data/prospective_dual/old';source.mkdir(parents=True)
    old_predictions=ImmutableJournal(source/'predictions');old_predictions.put('old:pandascore:10',baseline())
    ImmutableJournal(source/'outcomes')
    model=study/'scale.joblib';joblib.dump(Scale(),model)
    snap=study/'snapshot.json';snap.write_text(json.dumps(snapshots()[0]))
    manifest=dict(candidate_id='vrs-candidate',artifacts={'vrs_scalar':dict(path=str(model),sha256=sha(model))},code_hashes={},
        vrs_snapshot=dict(path=str(snap),sha256=sha(snap)))
    mp=study/'candidate.json';mp.write_text(json.dumps(manifest))
    protocol=dict(frozen_at='2026-11-17T19:00Z',window=WINDOW,baseline_journal=str(source),candidate_manifest=str(mp),candidate_manifest_sha256=sha(mp),
        max_journal_bytes=10000000,loop_seconds=30,network_enabled=False)
    (study/'protocol.json').write_text(json.dumps(protocol))
    (study/'runtime_hashes.json').write_text('{}')
    (study/'identity_map.json').write_text(json.dumps({'pandascore:1':'A','pandascore:2':'B'}))
    (study/'source_teams.json').write_text(json.dumps([dict(id=1,source_key='pandascore:1',name='A'),dict(id=2,source_key='pandascore:2',name='B')]))
    journal=tmp_path/'data/prospective_vrs/new'
    return watch,study,source,journal,now


def test_watcher_is_idempotent_preserves_old_journal_and_settles_same_series(live_fixture):
    watch,study,source,journal,now=live_fixture
    before={str(p):p.read_bytes() for p in source.rglob('*.json')}
    s=watch.Sidecar(study,journal,clock=lambda:now[0])
    assert s.tick()['new_predictions']==1
    assert s.tick()['new_predictions']==0
    assert all(Path(p).read_bytes()==v for p,v in before.items())
    p=s.predictions.read(next((journal/'predictions').glob('*.json')))
    assert p['probabilities']['series']['a']==pytest.approx(.7) and p['market']['p'] is None
    result=dict(source_key='pandascore:10',start='2026-11-19T12:00Z',end='2026-11-19T14:00Z',status='finished',team_a=1,team_b=2,winner=1,best_of=3)
    ImmutableJournal(source/'outcomes').put('old:pandascore:10',dict(result=result,observed_at='2026-11-19T14:01Z'))
    now[0]=pd.Timestamp('2026-11-19T14:02Z')
    assert s.tick()['new_outcomes']==1
    assert s.tick()['new_outcomes']==0
    outcome=s.outcomes.read(next((journal/'outcomes').glob('*.json')))
    assert outcome['eligible_primary'] and outcome['y']==1


def test_late_start_records_miss_and_never_backfills_or_rebinds(live_fixture):
    watch,study,source,journal,now=live_fixture
    now[0]=pd.Timestamp('2026-11-19T11:35Z')
    s=watch.Sidecar(study,journal,clock=lambda:now[0])
    assert s.tick()['new_predictions']==0
    assert len(list((journal/'missed').glob('*.json')))==1
    protocol=json.loads((study/'protocol.json').read_text());protocol['frozen_at']='2026-11-18T00:00Z'
    (study/'protocol.json').write_text(json.dumps(protocol))
    with pytest.raises(ValueError):watch.Sidecar(study,journal,clock=lambda:now[0])


def csv_input():
    return ('match_id,market,best_of,team_a,team_b,odds_a,odds_b,bookmaker,captured_at\n'
            'pandascore:10,series_winner,3,A,B,1.8,2.2,Manual,2026-11-19T11:28Z\n')


def cache(source):
    raw=dict(id=10,status='not_started',scheduled_at='2026-11-19T12:00Z',number_of_games=3,tournament={'tier':'S'},
        opponents=[dict(type='Team',opponent={'id':1,'name':'A'}),dict(type='Team',opponent={'id':2,'name':'B'})])
    (source/'cache.json').write_text(json.dumps(dict(available_at='2026-11-19T11:28Z',upcoming=[raw],past=[])))


def test_csv_receipt_is_immutable_and_quote_is_only_attached_if_received_in_time(live_fixture):
    watch,study,source,journal,now=live_fixture;cache(source)
    now[0]=pd.Timestamp('2026-11-19T11:29Z')
    s=watch.Sidecar(study,journal,clock=lambda:now[0]);path=study/'quotes.csv';path.write_text(csv_input())
    assert s.import_quotes(path)['imported']==1
    now[0]=pd.Timestamp('2026-11-19T11:30:02Z')
    assert s.import_quotes(path)['imported']==0
    assert s.tick()['new_predictions']==1
    row=s.predictions.read(next((journal/'predictions').glob('*.json')))
    assert row['market']['p']==pytest.approx(.55)
    assert pd.Timestamp(row['market']['received_at'])==pd.Timestamp('2026-11-19T11:29Z')


def test_late_csv_does_not_retroactively_become_primary_and_source_dirs_never_created(live_fixture):
    watch,study,source,journal,now=live_fixture;cache(source)
    s=watch.Sidecar(study,journal,clock=lambda:now[0]);path=study/'quotes.csv';path.write_text(csv_input())
    assert s.import_quotes(path)['imported']==1
    assert s.tick()['new_predictions']==1
    row=s.predictions.read(next((journal/'predictions').glob('*.json')))
    assert row['market']['p'] is None
    protocol=json.loads((study/'protocol.json').read_text());missing=study/'nonexistent_control'
    protocol['baseline_journal']=str(missing);(study/'protocol.json').write_text(json.dumps(protocol))
    with pytest.raises(ValueError):watch.Sidecar(study,journal.parent/'fresh',clock=lambda:now[0])
    assert not missing.exists()

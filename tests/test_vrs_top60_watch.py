import json
import base64
import gzip
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from cs2_predictor.prospective import ImmutableJournal
from scripts.run_baseline_research import sha
from scripts.vrs_top60_watch import FocusCollector, focus_snapshot

pytestmark=pytest.mark.fast


class Fixed:
    cutoff_='2026-09-12T00:00:00+00:00'
    def __init__(self,p):self.p=p
    def predict(self,frame,*args):return np.full(len(frame),self.p)


class Clock:
    def __init__(self):self.at=pd.Timestamp('2026-11-19T11:30:00Z')
    def __call__(self):
        self.at+=pd.Timedelta(milliseconds=1);return self.at


def snapshot(captured='2026-11-18T10:00:00Z',rank=12):
    return dict(nominal_date='2026-11-02T00:00:00Z',captured_at=captured,assumed_available_at='2026-11-04T00:00:00Z',
        teams={'A':dict(name='A',points=1800,rank=rank,players=[])} )


def test_focus_has_no_event_tier_gate_and_never_guesses_missing_or_future_rank():
    t=dict(team_a='A',team_b='unknown',tier='D')
    old=snapshot(rank=60);future=snapshot('2026-11-19T11:30:00Z',rank=1)
    result=focus_snapshot(t,[old,future],'2026-11-19T11:30:00Z',lambda t:t)
    assert result['eligible'] and result['rank_a']==60 and result['rank_b'] is None
    assert not focus_snapshot(t,[snapshot(rank=61)],'2026-11-19T11:30:00Z',lambda t:t)['eligible']
    assert not focus_snapshot(t,[future],'2026-11-19T11:30:00Z',lambda t:t)['eligible']
    latest=snapshot('2026-11-19T11:29:00Z',rank=61)
    assert not focus_snapshot(t,[old,latest],'2026-11-19T11:30:00Z',lambda t:t)['eligible']


@pytest.fixture
def source_fixture(tmp_path,monkeypatch):
    import scripts.vrs_top60_watch as mod
    monkeypatch.setattr(mod,'ROOT',tmp_path)
    source=tmp_path/'source';source.mkdir();ImmutableJournal(source/'predictions');ImmutableJournal(source/'outcomes')
    raw=dict(id=10,status='not_started',scheduled_at='2026-11-19T12:00Z',number_of_games=3,tournament={'tier':'D'},
        opponents=[dict(type='Team',opponent={'id':1,'name':'A'}),dict(type='Team',opponent={'id':2,'name':'B'})])
    (source/'cache.json').write_text(json.dumps(dict(available_at='2026-11-19T11:29:00Z',upcoming=[raw],past=[])))
    old=dict(id=7,source_key='pandascore:7',start='2026-11-18T10:00Z',end='2026-11-18T11:00Z',
        team_a=1,team_b=2,winner=2,status='finished',best_of=3,available_at='2026-11-18T11:02Z')
    (source/'observed_results.json').write_text(json.dumps({'pandascore:7':old}))
    study=tmp_path/'frozen';study.mkdir();files={}
    for name,p in [('old_series_bo',.4),('old_rich_cb',.6),('vrs_scalar',.8)]:
        path=study/(name+'.joblib');joblib.dump(Fixed(p),path);files[name]=dict(path=str(path),sha256=sha(path))
    snap=study/'seed.json';snap.write_text(json.dumps(snapshot()))
    manifest=dict(candidate_id='frozen-vrs',artifacts=files,code_hashes={},vrs_snapshot=dict(path=str(snap),sha256=sha(snap)))
    mp=study/'candidate.json';mp.write_text(json.dumps(manifest))
    inputs=study/'inputs.json';inputs.write_text(json.dumps(dict(available_at='2026-11-17T00:00Z',local=[],early=[],cb_early=[])))
    vs=tmp_path/'old_vrs';ImmutableJournal(vs/'vrs_snapshots').put('old_snapshot',dict(snapshot=snapshot()))
    protocol=dict(schema='vrs-top60-prospective-v1',frozen_at='2026-11-18T10:00Z',baseline_journal=str(source),
        candidate_manifest=str(mp),candidate_manifest_sha256=sha(mp),inputs_path=str(inputs),inputs_sha256=sha(inputs),
        vrs_journal=str(vs),loop_seconds=30,max_journal_bytes=250000000,
        window=dict(start='2026-11-19T00:00Z',end='2027-01-18T00:00Z',horizon_minutes=30,tolerance_seconds=120))
    for name,value in [('protocol',protocol),('runtime_hashes',{}),('identity_map',{'pandascore:1':'A','pandascore:2':'B'}),
                       ('source_teams',[dict(id=1,source_key='pandascore:1',name='A'),dict(id=2,source_key='pandascore:2',name='B')])]:
        (study/(name+'.json')).write_text(json.dumps(value))
    histories=[]
    def replay(rows):
        histories.append(rows)
        return pd.DataFrame([dict(id=r['id'],best_of=r.get('best_of',3),team_a=r.get('team_a',1),team_b=r.get('team_b',2)) for r in rows])
    monkeypatch.setattr(mod,'rich_replay',replay)
    monkeypatch.setattr(mod,'apply_policy',lambda p,frame,policy:p)
    clock=Clock();journal=tmp_path/'data/prospective_focus/top60'
    return mod,study,source,vs,journal,clock,histories


def test_d_event_pair_is_computed_without_old_forecast_and_sources_remain_read_only(source_fixture):
    mod,study,source,vs,journal,clock,histories=source_fixture
    before={str(p):p.read_bytes() for root in (source,vs) for p in root.rglob('*.json')}
    collector=FocusCollector(study,journal,clock=clock)
    assert collector.tick()['new_predictions']==1 and collector.tick()['new_predictions']==0
    assert not list((source/'predictions').glob('*.json'))
    assert all(Path(p).read_bytes()==value for p,value in before.items())
    row=collector.predictions.read(next((journal/'predictions').glob('*.json')))
    assert row['control']['probabilities']['series']['a']==pytest.approx(.5)
    assert row['probabilities']['series']['a']==pytest.approx(.65)
    assert row['information_cutoff']==row['control']['as_of'] and row['focus']['rank_b'] is None
    assert row['target']['tier']=='D' and row['market']['p'] is None
    assert all(any(r['source_key']=='pandascore:7' for r in history) for history in histories)


def test_late_completion_is_missed_and_cannot_be_replayed_after_the_horizon(source_fixture):
    mod,study,source,vs,journal,clock,histories=source_fixture
    collector=FocusCollector(study,journal,clock=clock)
    original=collector.cb.predict
    def slow(frame,*args):clock.at+=pd.Timedelta(seconds=130);return original(frame,*args)
    collector.cb.predict=slow
    assert collector.tick()['new_predictions']==0
    assert len(list((journal/'missed').glob('*.json')))==1
    assert collector.tick()['new_predictions']==0
    assert not list((journal/'predictions').glob('*.json'))


def test_future_result_is_not_in_history_or_used_to_mark_target_resolved(source_fixture):
    mod,study,source,vs,journal,clock,histories=source_fixture
    records=json.loads((source/'observed_results.json').read_text())
    records['pandascore:10']=dict(records['pandascore:7'],id=-10,source_key='pandascore:10',available_at='2026-11-19T15:00Z')
    (source/'observed_results.json').write_text(json.dumps(records))
    collector=FocusCollector(study,journal,clock=clock)
    assert collector.tick()['new_predictions']==1
    # The intentional future-dated feature probe has this source key too; its
    # synthetic ID/end distinguish it from the unavailable real outcome row.
    assert all(not any(r['id']==-10 for r in history) for history in histories)


def test_frozen_history_rows_with_later_availability_do_not_leak(source_fixture):
    mod,study,source,vs,journal,clock,histories=source_fixture
    collector=FocusCollector(study,journal,clock=clock)
    unavailable=dict(id=8,source_key='pandascore:8',start='2026-11-18T10:00Z',end='2026-11-18T11:00Z',
        team_a=1,team_b=2,winner=2,status='finished',best_of=3,available_at='2026-11-19T15:00Z')
    collector.inputs['local']=[unavailable]
    cb_early,early,local=collector._history(collector.state(),'2026-11-19T11:30Z')
    assert all(row['id']!=8 for row in local)


def test_actual_start_and_result_identity_checked_at_immutable_settlement(source_fixture):
    mod,study,source,vs,journal,clock,histories=source_fixture
    collector=FocusCollector(study,journal,clock=clock);assert collector.tick()['new_predictions']==1
    records=json.loads((source/'observed_results.json').read_text())
    records['pandascore:10']=dict(id=-10,source_key='pandascore:10',start='2026-11-19T12:10Z',end='2026-11-19T14:00Z',
        status='finished',best_of=3,team_a=1,team_b=2,winner=1,available_at='2026-11-19T14:01Z')
    (source/'observed_results.json').write_text(json.dumps(records));clock.at=pd.Timestamp('2026-11-19T14:02Z')
    assert collector.tick()['new_outcomes']==1 and collector.tick()['new_outcomes']==0
    result=collector.outcomes.read(next((journal/'outcomes').glob('*.json')))
    assert result['y']==1 and not result['eligible_primary'] and 'actual_horizon_changed' in result['exclusion_reasons']


def test_source_capture_and_study_binding_cannot_be_future_or_changed(source_fixture):
    mod,study,source,vs,journal,clock,histories=source_fixture
    collector=FocusCollector(study,journal,clock=clock)
    cache=json.loads((source/'cache.json').read_text());cache['available_at']='2026-11-19T15:00Z'
    (source/'cache.json').write_text(json.dumps(cache))
    with pytest.raises(ValueError):collector.tick()
    protocol=json.loads((study/'protocol.json').read_text());protocol['max_journal_bytes']+=1
    (study/'protocol.json').write_text(json.dumps(protocol))
    with pytest.raises(ValueError):FocusCollector(study,journal,clock=clock)


def test_replay_evidence_is_compressed_immutable_and_survives_source_revisions(source_fixture):
    mod,study,source,vs,journal,clock,histories=source_fixture
    collector=FocusCollector(study,journal,clock=clock);assert collector.tick()['new_predictions']==1
    row=collector.predictions.read(next((journal/'predictions').glob('*.json')))
    context=collector.source_contexts.read(Path(row['baseline_reference']['path']))
    blob=collector.source_states.read(Path(context['state_path']))
    evidence=json.loads(gzip.decompress(base64.b64decode(blob['gzip_base64'])))
    assert evidence['observed']['pandascore:7']['winner']==2
    (source/'observed_results.json').write_text('{}')
    again=collector.source_states.read(Path(context['state_path']))
    assert again==blob and row['source_context_sha256']==sha(row['baseline_reference']['path'])


def test_ambiguous_manual_market_cannot_block_the_model_pair(source_fixture):
    mod,study,source,vs,journal,clock,histories=source_fixture
    collector=FocusCollector(study,journal,clock=clock)
    for i in (1,2):
        collector.quotes.put(str(i),dict(match_id='pandascore:10',best_of=3,market='series_winner',team_a=1,team_b=2,
            odds_a=1.8,odds_b=2.2,bookmaker='Book'+str(i),captured_at='2026-11-19T11:28:00Z',received_at='2026-11-19T11:29:00Z'))
    assert collector.tick()['new_predictions']==1
    row=collector.predictions.read(next((journal/'predictions').glob('*.json')))
    assert row['market']['p'] is None and row['market']['status']=='invalid_or_ambiguous_quote'

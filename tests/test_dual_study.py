import pytest
from scripts.dual_study import study_window,prediction_due,admit_context

pytestmark=pytest.mark.fast


def test_fresh_window_starts_after_freeze_embargo_and_is_fixed_sixty_days():
    window=study_window('2026-11-17T12:00Z')
    assert window['start']=='2026-11-19T00:00:00+00:00'
    assert window['end']=='2027-01-18T00:00:00+00:00'


def test_due_never_backfills_resolved_past_or_out_of_window_matches():
    window=study_window('2026-11-17T12:00Z')
    target=dict(start='2026-11-19T12:00Z',status='not_started',winner=None,end=None)
    assert prediction_due(target,'2026-11-19T11:30Z',window)
    assert not prediction_due(target,'2026-11-19T11:35Z',window)
    assert not prediction_due({**target,'winner':1},'2026-11-19T11:30Z',window)
    assert not prediction_due(target,'2026-11-17T11:30Z',window)


def test_context_does_not_backdate_veto_or_turn_seven_players_into_five():
    assert not admit_context('veto',{'captured_at':'2026-11-19T12:10Z'},'2026-11-19T11:30Z')['available']
    roster=admit_context('lineup',{'captured_at':'2026-11-19T11:00Z','player_ids':list(range(7))},'2026-11-19T11:30Z')
    assert roster['available'] and roster['kind']=='announced_pool' and not roster['confirmed_five']
    assert not admit_context('veto',{},'2026-11-19T11:30Z')['available']


class FakeModel:
    maps_=['de_nuke']
    schema_='premap-early-source-adr-v1'
    def predict(self,rows):
        import numpy as np
        return np.full(len(rows),.5)


class FakeClient:
    def request(self,path,params):
        if path.endswith('/past'):return []
        return [dict(id=10,status='not_started',scheduled_at='2026-11-19T12:00Z',number_of_games=3,
            tournament={'tier':'S'},opponents=[dict(type='Team',opponent={'id':1,'name':'A'}),dict(type='Team',opponent={'id':2,'name':'B'})])]


@pytest.fixture
def study_fixture(tmp_path,monkeypatch):
    import json,joblib
    import pandas as pd
    import scripts.dual_study_watch as watch
    monkeypatch.setattr(watch,'ROOT',tmp_path)
    counter=iter(range(1000))
    monkeypatch.setattr(watch,'clock',lambda:pd.Timestamp('2026-11-19T11:30:00Z')+pd.Timedelta(microseconds=next(counter)))
    study=tmp_path/'study';study.mkdir()
    protocol=dict(frozen_at='2026-11-17T12:00Z',window=study_window('2026-11-17T12:00Z'),source_poll_seconds=900,
                  max_source_requests=4,max_storage_bytes=10000000)
    for name,value in [('protocol',protocol),('artifact_hashes',{}),('runtime_hashes',{}),('inputs',dict(local=[],early=[],cb_early=[],
        teams=[{'source_key':'pandascore:1','id':1},{'source_key':'pandascore:2','id':2}],canonical_teams={},map_records=[],available_at='2026-11-17T12:00Z'))]:
        (study/(name+'.json')).write_text(json.dumps(value))
    for name in ('series_bo','series_cb','map_cb'):joblib.dump(FakeModel(),study/(name+'.joblib'))
    return watch,study,tmp_path/'data/prospective_dual/test'


def test_live_collector_writes_once_and_missing_market_is_not_zero(study_fixture):
    watch,study,journal=study_fixture
    collector=watch.Collector(study,journal,FakeClient())
    assert collector.tick()['new_predictions']==1
    assert collector.tick()['new_predictions']==0
    payload=collector.predictions.read(next((journal/'predictions').glob('*.json')))
    assert payload['market']['p'] is None and payload['probabilities']['de_nuke']['a']==.5


def test_existing_journal_cannot_be_silently_rebound_to_another_recipe(study_fixture):
    import json
    watch,study,journal=study_fixture
    watch.Collector(study,journal,FakeClient())
    protocol=json.loads((study/'protocol.json').read_text());protocol['frozen_at']='2026-11-18T00:00Z'
    (study/'protocol.json').write_text(json.dumps(protocol))
    with pytest.raises(ValueError,match='another study'):
        watch.Collector(study,journal,FakeClient())

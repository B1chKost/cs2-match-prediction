from copy import deepcopy

import numpy as np
import pytest

from cs2_predictor.map_data import repair_confirmed_history
from cs2_predictor.map_training import deduplicated_columns,SymmetricMapModel
from cs2_predictor.maps import combined_features

pytestmark=pytest.mark.fast


def mapping_fixture():
    sources=[dict(id=str(i),teams=['Falcons','Other'],event='Cup 2026',stage='Final',start=f'2026-06-0{i}T10:00:00Z') for i in (1,2)]
    data=dict(records=[dict(team_a='hltv:team:11283',team_b='hltv:team:2',team_a_name='Falcons',team_b_name='Other')],
              links=[dict(source=s) for s in sources],series=[dict(rlin_series_id=s['id'],best_of=3,winner='Falcons') for s in sources],teams={},
              history=[dict(id='pandascore:1',series_id='pandascore:1',source_kind='pandascore',team_a='pandascore:130564',team_b='pandascore:9'),
                       dict(id='other',series_id='other',source_kind='pandascore',team_a='pandascore:137508',team_b='pandascore:9')],fixtures=[])
    raw={f'pandascore:{s["id"]}':dict(status='finished',opponents=[{'opponent':{'id':130564,'name':'Team Falcons'}},{'opponent':{'id':9,'name':'Other'}}],
         league={'name':'Cup'},serie={'full_name':'2026'},tournament={'name':'Final'},scheduled_at=s['start'],begin_at=s['start'],number_of_games=3,winner_id=130564) for s in sources}
    return data,raw


def test_confirmed_id_repair_restores_history_and_parent_without_merging_academy():
    data,raw=mapping_fixture();fixed,audit=repair_confirmed_history(data,raw)
    assert fixed['teams']['pandascore:130564']['canonical']=='hltv:team:11283'
    assert fixed['history'][0]['team_a']=='hltv:team:11283'
    assert fixed['history'][0]['series_id']=='rlin:1'
    assert fixed['history'][1]['team_a']=='pandascore:137508'
    assert data['history'][0]['team_a']=='pandascore:130564'
    raw['pandascore:2']['winner_id']=9
    fixed,_=repair_confirmed_history(data,raw)
    assert 'pandascore:130564' not in fixed['teams']


def test_exact_dedup_is_train_only_and_does_not_change_legacy_matrix():
    rows=[{'features':{'map_wr_diff':.1,'wr180_diff':.1}},{'features':{'map_wr_diff':None,'wr180_diff':None}}]
    keep,dropped=deduplicated_columns(rows,['map_wr_diff','wr180_diff'])
    assert keep==['map_wr_diff'] and dropped=={'wr180_diff':'map_wr_diff'}
    model=SymmetricMapModel('catboost','B');model.maps=['de_nuke']
    record=dict(map_name='de_nuke',features={'map_wr_diff':.1,'wr180_diff':.1,'team_a_win':1})
    before=model.matrix([record]);model.input_columns=keep
    assert model.matrix([record]).shape[1]==2
    del model.input_columns
    assert np.array_equal(model.matrix([record]),before)


def test_target_result_and_aggregates_never_enter_feature_or_model_input():
    target=dict(series_id='s',team_a='A',team_b='B',map_name='de_nuke',start='2026-02-01T00:00:00Z',best_of=3,team_a_win=0,aggregates={'A':{'adr':9999}})
    prior=dict(id='old',series_id='old',team_a='A',team_b='B',map_name='de_nuke',source_kind='rlin_map',team_a_win=1,
               start='2026-01-01T00:00:00Z',ended_at='2026-01-02T00:00:00Z',available_at='2026-01-02T00:00:00Z')
    f=combined_features(target,[prior]);changed=deepcopy(target);changed.update(team_a_win=1,aggregates={'A':{'adr':-9999}},round_score={'A':99,'B':0})
    assert combined_features(changed,[prior,{**prior,'series_id':'s'}])==f
    model=SymmetricMapModel('catboost','B');model.maps=['de_nuke']
    assert np.array_equal(model.matrix([{**target,'features':f}]),model.matrix([{**changed,'features':{**f,'team_a_win':1,'aggregates':9999}}]))



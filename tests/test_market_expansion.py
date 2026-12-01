import pytest
from scripts.market_expansion import confirm_played_series

pytestmark=pytest.mark.fast


def match():
    return dict(id='m',status='completed',format='bo3',result_type=None,team_a_id='A',team_b_id='B',
                score_a=2,score_b=0,winner_team_id='A')


def maps():
    return [dict(match_id='m',id='map'+str(i),map_number=i,status='played',map_name='de_nuke',score_a=13,score_b=8)
            for i in (1,2)]


def test_null_result_type_can_be_confirmed_by_complete_map_scores():
    result=confirm_played_series(match(),maps())
    assert result['passed'] and result['evidence']=='played_maps_reconcile_series'


def test_missing_conflicting_or_forfeit_maps_are_not_silently_accepted():
    assert not confirm_played_series(match(),maps()[:1])['passed']
    bad=maps();bad[1]['score_a'],bad[1]['score_b']=8,13
    assert not confirm_played_series(match(),bad)['passed']
    assert not confirm_played_series({**match(),'result_type':'walkover'},maps())['passed']
    bad=maps();bad[0]['status']='unplayed'
    assert not confirm_played_series(match(),bad)['passed']


def test_map_parent_and_duplicate_ids_must_agree():
    bad=maps();bad[1]['id']=bad[0]['id']
    assert not confirm_played_series(match(),bad)['passed']
    bad=maps();bad[1]['match_id']='other'
    assert not confirm_played_series(match(),bad)['passed']

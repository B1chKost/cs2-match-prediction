from copy import deepcopy
import pytest
from scripts.market_benchmark import select_market_pair

pytestmark=pytest.mark.fast


def pair(time='2026-08-23T11:00:00Z'):
    return [dict(match_id='match',market_id='market',source='eo_market',market_type='match_winner',
                 map_number=None,in_play=False,book_count=3,captured_at=time,input_oldest_at=time,
                 participant_id=team,price=price,is_winner=None) for team,price in [('A',1.25),('B',5.)]]


def test_market_cutoff_excludes_future_live_and_wrong_target():
    old=pair();future=pair('2026-08-23T12:00Z');live=[{**r,'in_play':True} for r in future]
    wrong=[{**r,'market_type':'map_winner','map_number':1} for r in future]
    result=select_market_pair([*old,*future,*live,*wrong],'match','A','B','2026-08-23T11:30Z')
    assert result['p_market']==pytest.approx(.8)
    assert result['captured_at']=='2026-08-23T11:00:00+00:00'
    assert result['probability_method']=='provider_fair_reciprocal'


def test_market_side_orientation_and_unsettled_is_not_loss():
    result=select_market_pair(pair(),'match','B','A','2026-08-23T11:30Z')
    assert result['p_market']==pytest.approx(.2)
    assert 'y' not in result


def test_incoherent_or_missing_pairs_fail_closed():
    rows=pair();rows[1]['captured_at']='2026-08-23T10:00Z'
    assert select_market_pair(rows,'match','A','B','2026-08-23T11:30Z') is None
    rows=pair();rows[1]['price']=1.25
    with pytest.raises(ValueError,match='fair'):
        select_market_pair(rows,'match','A','B','2026-08-23T11:30Z')

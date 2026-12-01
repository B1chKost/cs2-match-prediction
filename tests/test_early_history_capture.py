import json

import pytest

from scripts.collect_early_history import capture


def row(i):
    return dict(id=i,begin_at='2026-01-03T10:00:00Z',end_at='2026-01-03T12:00:00Z',status='finished',winner_id=1,number_of_games=3,
        opponents=[dict(type='Team',opponent=dict(id=1,name='A')),dict(type='Team',opponent=dict(id=2,name='B'))],
        tournament=dict(id=100,name='Cup',tier='S'))


class Fake:
    def __init__(self,rows):self.rows=rows;self.calls=[]
    def request(self,path,params):self.calls.append((path,params));return self.rows


@pytest.mark.fast
def test_capture_reuses_verified_cache_and_does_not_fetch_unneeded_pages(tmp_path):
    client=Fake([row(1),row(2)])
    first=capture(client,tmp_path,'2026-01-01T00:00Z','2026-05-12T00:00Z',sleep=lambda _:None)
    assert first['rows']==2 and first['complete']
    before=(tmp_path/'pandascore_page_0001.json').read_bytes()
    second=capture(client,tmp_path,'2026-01-01T00:00Z','2026-05-12T00:00Z',sleep=lambda _:None)
    assert second['rows']==2 and len(client.calls)==1
    assert (tmp_path/'pandascore_page_0001.json').read_bytes()==before
    assert client.calls[0][1]['range[begin_at]'].startswith('2026-01-01')


@pytest.mark.fast
def test_capture_budget_and_wrong_range_fail_closed(tmp_path):
    with pytest.raises(ValueError,match='page budget'):
        capture(Fake([row(i) for i in range(100)]),tmp_path/'budget','2026-01-01T00:00Z','2026-05-12T00:00Z',max_pages=1,sleep=lambda _:None)
    with pytest.raises(ValueError,match='range'):
        capture(Fake([{**row(1),'begin_at':'2026-11-01T00:00Z'}]),tmp_path/'wrong','2026-01-01T00:00Z','2026-05-12T00:00Z',sleep=lambda _:None)

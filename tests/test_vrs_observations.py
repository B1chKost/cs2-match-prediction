import json
import pandas as pd
import pytest

from scripts.vrs_observations import monthly_source,capture_vrs
from cs2_predictor.prospective import ImmutableJournal

pytestmark=pytest.mark.fast


@pytest.mark.parametrize('at,date',[('2026-11-17T12:00Z','2026_11_02'),('2026-11-01T12:00Z','2026_10_05'),('2027-01-01T12:00Z','2026_12_07')])
def test_source_month_never_selects_future_publication(at,date):
    assert monthly_source(at)['url'].endswith('standings_global_'+date+'.md')


class Response:
    def __init__(self,status=200,body=None):
        self.status_code=status
        self.body=body or b'### Standings as of 2026_11_02<br />\n| 1 | 2000 | Alpha | a, b, c, d, e | [details](x) |\n'
    def iter_content(self,chunk_size):yield self.body
    def close(self):pass


def test_live_capture_records_real_capture_and_ranked_core_without_claiming_match_lineup(tmp_path):
    calls=[];clock=lambda:pd.Timestamp('2026-11-19T10:00Z')
    def fetch(url):calls.append(url);return Response()
    result=capture_vrs(tmp_path,{'alpha':{'A'}},clock=clock,fetch=fetch)
    assert result['status']=='captured' and len(calls)==1
    j=ImmutableJournal(tmp_path/'vrs_snapshots');row=j.read(next((tmp_path/'vrs_snapshots').glob('*.json')))
    assert pd.Timestamp(row['snapshot']['captured_at'])==clock()
    rosters=ImmutableJournal(tmp_path/'roster_observations');r=rosters.read(next((tmp_path/'roster_observations').glob('*.json')))
    assert r['confirmed_match_lineup'] is False and r['teams']['A']['ranked_core']==['a','b','c','d','e']
    assert capture_vrs(tmp_path,{'alpha':{'A'}},clock=clock,fetch=fetch)['status']=='not_due'
    assert len(calls)==1


def test_access_failure_is_not_retried_or_backfilled_and_budget_is_hard(tmp_path):
    calls=[]
    def fetch(url):calls.append(url);return Response(403)
    result=capture_vrs(tmp_path,{},clock=lambda:pd.Timestamp('2026-11-19T10:00Z'),fetch=fetch)
    assert result['status']=='blocked'
    assert capture_vrs(tmp_path,{},clock=lambda:pd.Timestamp('2026-11-20T10:01Z'),fetch=fetch)['status']=='blocked'
    assert len(calls)==1 and not list((tmp_path/'vrs_snapshots').glob('*.json'))
    fresh=tmp_path/'fresh'
    assert capture_vrs(fresh,{},clock=lambda:pd.Timestamp('2026-11-19T10:00Z'),fetch=fetch,max_requests=0)['status']=='budget_exhausted'
    assert len(calls)==1


def test_oversized_body_is_not_admitted_as_snapshot(tmp_path):
    def fetch(url):return Response(body=b'x'*1024)
    result=capture_vrs(tmp_path,{},clock=lambda:pd.Timestamp('2026-11-19T10:00Z'),fetch=fetch,max_bytes=100)
    assert result['status']=='invalid_response'
    assert not list((tmp_path/'vrs_snapshots').glob('*.json'))

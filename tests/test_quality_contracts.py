"""TDD contracts for audit-only gates; no changes to live ML semantics."""
import copy
import pandas as pd
import pytest

from cs2_predictor.quality import audit_match_rows, audit_temporal_partition, require_event_training_manifest

pytestmark = pytest.mark.fast


def row(**changes):
    return dict(id='1', team_a_id='a', team_b_id='b', tournament_id='cup', tournament_tier='A',
                start='2026-01-01T10:00:00Z', end='2026-01-01T12:00:00Z', status='finished',
                winner_id='a', best_of=3, **changes)


def test_pandascore_gate_valid_and_duplicate():
    assert audit_match_rows([row()]) == []
    assert 'duplicate_id' in {e['code'] for e in audit_match_rows([row(),row()])}


@pytest.mark.parametrize('changes,code', [
    ({'team_b_id':'a'},'team_ids'), ({'tournament_id':None},'tournament_id'),
    ({'winner_id':'stranger'},'winner'), ({'winner_id':None},'finished_incomplete'),
    ({'start':'2026-01-01T10:00:00'},'timestamp'), ({'end':'2026-01-01T09:00:00Z'},'time_order'),
    ({'status':'not_started'},'prematch_result'), ({'tournament_tier':'D'},'tier'),
    ({'best_of':2},'best_of')])
def test_pandascore_gate_rejects_invalid(changes,code):
    sample=row()
    sample.update(changes)
    assert code in {e['code'] for e in audit_match_rows([sample])}


def test_purged_temporal_partition():
    train=pd.DataFrame([dict(id=1,start='2026-01-01T10:00Z',end='2026-01-01T12:00Z')])
    val=pd.DataFrame([dict(id=2,start='2026-01-02T10:00Z',end='2026-01-02T12:00Z')])
    test=pd.DataFrame([dict(id=3,start='2026-01-03T10:00Z',end='2026-01-03T12:00Z')])
    assert audit_temporal_partition(train,val,test,'2026-01-02T00:00Z','2026-01-03T00:00Z','2026-01-04T00:00Z')==[]
    train.loc[0,'end']='2026-01-02T00:00Z'
    assert 'train_boundary' in audit_temporal_partition(train,val,test,'2026-01-02T00:00Z','2026-01-03T00:00Z','2026-01-04T00:00Z')
    val.loc[0,'id']=1
    assert 'overlapping_ids' in audit_temporal_partition(train,val,test,'2026-01-02T00:00Z','2026-01-03T00:00Z','2026-01-04T00:00Z')


def verified_manifest():
    return dict(technical_status='success',qc_passed=True,file_sha256='a'*64,verified_sha256='a'*64,
                parsed_rounds=24,expected_rounds=24,score=[13,11],expected_score=[13,11],
                team_ids=['pandascore:1','pandascore:2'],expected_team_ids=['pandascore:2','pandascore:1'],
                map_name='de_nuke',expected_map_name='de_nuke',
                steamids=[str(76561198000000000+i) for i in range(10)],
                matching_status='confirmed',matching_evidence='Reviewed stable IDs',
                played_at='2026-01-01T10:00:00Z',available_at='2026-01-01T14:00:00Z')


def test_event_gate_requires_qc_not_just_parser_success():
    record=verified_manifest()
    require_event_training_manifest(record,'2026-01-02T00:00:00Z')
    record['qc_passed']=False
    with pytest.raises(ValueError,match='qc'):
        require_event_training_manifest(record,'2026-01-02T00:00:00Z')


@pytest.mark.parametrize('key,value', [
    ('technical_status','failed'),('file_sha256','b'*64),('parsed_rounds',23),('score',[13,10]),
    ('team_ids',['pandascore:3','pandascore:2']),('map_name','de_mirage'),
    ('steamids',[float(76561198000000000)]*10),('matching_status','needs_review'),
    ('matching_evidence',''),('available_at','2026-01-02T00:00:00Z'),('played_at','2026-01-03T00:00:00Z')])
def test_event_gate_rejects_unverified_maps(key,value):
    record=verified_manifest()
    record[key]=value
    with pytest.raises(ValueError):
        require_event_training_manifest(record,'2026-01-02T00:00:00Z')

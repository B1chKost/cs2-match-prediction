import json
import pytest
from cs2_predictor.prospective import ImmutableJournal,write_prediction_once,validate_prediction

pytestmark=pytest.mark.fast


def prediction():
    return dict(schema='prospective-baseline-v3-v1',as_of='2026-11-15T10:00:00Z',
        target=dict(id=1,start='2026-11-16T10:00:00Z',status='not_started',winner=None,end=None),
        source=dict(available_at='2026-11-15T09:00:00Z',snapshot_sha256='a'*64),
        probabilities=dict(lr_v3=dict(a=.4,b=.6,model_version='unit',created_at='2026-11-14T10:00:00Z')),
        features=dict(elo_diff=1))


def test_append_only_first_forecast_no_recompute(tmp_path):
    journal=ImmutableJournal(tmp_path)
    path,created=write_prediction_once(journal,'bundle:match',prediction)
    assert created and journal.read(path)['features']=={'elo_diff':1}
    def forbidden():
        pytest.fail('An existing prediction was recomputed')
    again,created=write_prediction_once(journal,'bundle:match',forbidden)
    assert again==path and not created
    with pytest.raises(FileExistsError):
        journal.put('bundle:match',prediction())


@pytest.mark.parametrize('field,value',[('as_of','2026-11-16T10:00:00Z'),('available_at','2026-11-15T11:00:00Z'),('a',float('nan')),('b',.7)])
def test_prediction_rejects_leakage_and_invalid_probabilities(field,value):
    sample=prediction()
    if field=='as_of':sample[field]=value
    elif field=='available_at':sample['source'][field]=value
    else:sample['probabilities']['lr_v3'][field]=value
    with pytest.raises(ValueError):validate_prediction(sample)


def test_checksum_detects_tampering(tmp_path):
    journal=ImmutableJournal(tmp_path)
    path=journal.put('key',prediction())
    data=json.loads(path.read_text())
    data['payload']['features']['elo_diff']=999
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='checksum'):journal.read(path)


def test_prediction_completed_after_start_is_rejected():
    sample=prediction()
    sample['prediction_completed_at']='2026-11-16T10:00:01Z'
    with pytest.raises(ValueError,match='completed'):
        validate_prediction(sample)

import pytest

from cs2_predictor.map_training import predict_maps

pytestmark=pytest.mark.fast


class Model:
    schema='premap-v1-historical-backtest-combined-v1'
    maps=['de_nuke','de_mirage']
    def predict(self,rows):return [.63]*len(rows)


def test_predict_supported_maps_uses_fitted_model_and_handles_cold_history():
    data=dict(records=[dict(team_a='A',team_b='B',team_a_name='Alpha',team_b_name='Beta')],history=[],teams={})
    rows=predict_maps('Alpha','Beta','2026-01-01T00:00:00Z',data=data,model=Model())
    assert {r['map_name'] for r in rows}==set(Model.maps)
    assert all(r['team_a']==.63 and r['team_b']==.37 and r['history_a']==0 for r in rows)
    with pytest.raises(ValueError,match='Unsupported'):
        predict_maps('A','B','2026-01-01T00:00:00Z',data=data,model=Model(),pool=['de_missing'])
    model=Model();model.fit_cutoff='2026-02-01T00:00:00Z'
    with pytest.raises(ValueError,match='training cutoff'):
        predict_maps('A','B','2026-01-01T00:00:00Z',data=data,model=model)
    data['series']=[dict(id='s1',event='Old',start='2025-12-01T00:00:00Z'),dict(id='s2',event='Later',start='2026-03-01T00:00:00Z')]
    data['map_catalog']=[dict(series_id='s1',map_name='de_nuke'),dict(series_id='s2',map_name='de_mirage')]
    assert [r['map_name'] for r in predict_maps('A','B','2026-02-01T00:00:00Z',data=data,model=Model())]==['de_nuke']
    data['fixtures']=[dict(team_a='pandascore:777',team_b='pandascore:888',team_a_name='New A',team_b_name='New B')]
    assert predict_maps('New A','New B','2026-02-01T00:00:00Z',data=data,model=Model())[0]['team_a']==.63

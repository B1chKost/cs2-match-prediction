import pytest

from scripts.workbench_refresh import ResultsClient
from cs2_predictor.ingest import PandaScore


@pytest.mark.fast
def test_finished_request_has_time_window(monkeypatch):
    monkeypatch.setattr(PandaScore, "request", lambda self, path, params: params)
    params = {"page": 1}
    client = ResultsClient(token="fixture")
    result = client.request("csgo/matches/past", params)
    assert result["filter[status]"] == "finished"
    assert "range[end_at]" in result
    assert client.request("csgo/matches/upcoming", params) == {"page": 1}

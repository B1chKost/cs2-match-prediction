from cs2_predictor.db import database
from cs2_predictor.ingest import sync


def test_progress_does_not_change_import_reports(tmp_path):
    class Client:
        def pages(self, endpoint, params):
            yield []
        def tournament(self, identifier):
            raise AssertionError("No tournaments in empty page")
    messages = []
    with database(tmp_path / "progress.db")() as session:
        result = sync(session, client=Client(), progress=messages.append)
    assert len(result) == 2
    assert all(report["received"] == 0 for report in result)
    assert any(message.startswith("Requesting past") for message in messages)
    assert any("upcoming page 1" in message for message in messages)

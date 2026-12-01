import json
import pytest
from demo_ingestion.rlin_checkpoint import Checkpoint, durable_json

pytestmark = pytest.mark.fast

@pytest.mark.parametrize('bad',[b'\0'*100,b'{"partial":',b''])
def test_corrupt_report_recovers_from_sqlite(tmp_path,bad):
    with Checkpoint(tmp_path) as c:
        c.put('map',{'verified':True})
        c.export()
        (tmp_path/'processing_manifest.json').write_bytes(bad)
        assert c.export()=={'map':{'verified':True}}
        assert json.loads((tmp_path/'processing_manifest.json').read_text())['map']['verified']

def test_single_writer_and_stale_lock(tmp_path):
    with Checkpoint(tmp_path):
        with pytest.raises(RuntimeError,match='writer'):
            with Checkpoint(tmp_path): pass
    with Checkpoint(tmp_path): pass

def test_failed_replace_keeps_previous_json(tmp_path,monkeypatch):
    import os
    path=tmp_path/'report.json'
    durable_json(path,{'old':True})
    def fail(*args): raise OSError('simulated interruption')
    monkeypatch.setattr(os,'replace',fail)
    with pytest.raises(OSError):durable_json(path,{'new':True})
    assert json.loads(path.read_text())=={'old':True}

def test_idempotent_checkpoint(tmp_path):
    with Checkpoint(tmp_path) as c:
        c.put('a',{'verified':True});c.put('a',{'verified':True})
        assert c.export()=={'a':{'verified':True}}

def test_corrupt_progress_is_derived_again(tmp_path):
    with Checkpoint(tmp_path) as c:
        c.put('a',{'lossless_roundtrip':True,'event_qc_passed':False})
        (tmp_path/'processing_progress.json').write_bytes(b'\0'*50)
        c.export()
        progress=json.loads((tmp_path/'processing_progress.json').read_text())
        assert progress['schema_version']==1
        assert progress['processed']==1
        assert progress['quarantined']==1

def test_sqlite_checksum_failure_does_not_replace_report(tmp_path):
    with Checkpoint(tmp_path) as c:
        c.put('a',{'verified':True});c.export()
        before=(tmp_path/'processing_manifest.json').read_bytes()
        c.db.execute("update checkpoint set body='{}'");c.db.commit()
        with pytest.raises(ValueError,match='integrity'):c.export()
        assert (tmp_path/'processing_manifest.json').read_bytes()==before

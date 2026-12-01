from datetime import datetime,timedelta,timezone
import pytest
from cs2_predictor.prospective_watch import run_loop

pytestmark=pytest.mark.fast


def test_watch_is_bounded_and_no_unnecessary_polling(tmp_path):
    now=[datetime(2026,11,16,tzinfo=timezone.utc)]
    calls=[]
    def sleep(seconds):now[0]+=timedelta(seconds=seconds)
    status=run_loop(lambda:calls.append(now[0]),lambda:now[0],sleep,
                    now[0]+timedelta(seconds=125),60,tmp_path/'STOP')
    assert status=='window_complete' and len(calls)==3
    stop=tmp_path/'STOP'
    stop.touch()
    assert run_loop(lambda:pytest.fail('Stopped collector ran'),lambda:now[0],sleep,
                    now[0]+timedelta(days=1),60,stop)=='stopped'


def test_watch_propagates_integrity_errors(tmp_path):
    now=datetime(2026,11,16,tzinfo=timezone.utc)
    def broken():raise ValueError('checksum mismatch')
    with pytest.raises(ValueError,match='checksum'):
        run_loop(broken,lambda:now,lambda _:None,now+timedelta(hours=1),60,tmp_path/'STOP')


def test_watcher_refuses_silently_changed_inference_code(tmp_path):
    from cs2_predictor.prospective_watch import verify_runtime
    frozen,live=tmp_path/'frozen',tmp_path/'live'
    frozen.mkdir();live.mkdir()
    (frozen/'model.py').write_text('version one')
    (live/'model.py').write_text('version one')
    verify_runtime(frozen,live)
    (live/'model.py').write_text('version two')
    with pytest.raises(ValueError,match='runtime code'):
        verify_runtime(frozen,live)

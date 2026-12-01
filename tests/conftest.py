"""Offline, temporary-database test harness and marker policy."""
import hashlib
import os
from pathlib import Path
import socket
import threading

import pytest
from hypothesis import settings

ROOT=Path(__file__).resolve().parents[1]
settings.register_profile('ci',max_examples=60,deadline=None,derandomize=True,database=None)
settings.load_profile(os.getenv('HYPOTHESIS_PROFILE','ci'))


def protected_hashes():
    paths=[ROOT/'data/cs2.db']+list((ROOT/'artifacts').rglob('*.joblib'))
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}


def pytest_sessionstart(session):
    session._protected_hashes=protected_hashes()


def pytest_sessionfinish(session,exitstatus):
    before=session._protected_hashes
    after=protected_hashes()
    if before!=after:
        session.exitstatus=1
        reporter=session.config.pluginmanager.get_plugin('terminalreporter')
        if reporter:
            reporter.write_sep('!','Protected production DB/model files changed during tests',red=True)


def pytest_collection_modifyitems(items):
    synthetic_training={'test_end_to_end_models_forecast_settlement','test_sparse_data_is_honest_baseline',
        'test_future_labels_excluded_from_training','test_streamlit_pages',
        'test_all_pipelines_reload_exactly_and_leave_production_unchanged'}
    fast_files={'test_metrics.py','test_quality_contracts.py','test_ml_properties.py','test_continuous_golden.py',
                'test_quality_reporting.py','test_ci_policy.py'}
    for item in items:
        name=Path(str(item.path)).name
        expected=item.get_closest_marker('xfail')
        if expected:
            registry={'test_raw_legacy_swap':'AUD-001','test_legacy_missing_indicators':'AUD-002'}
            if (name!='test_known_defects.py' or item.originalname not in registry or not expected.kwargs.get('strict')
                    or not expected.kwargs.get('reason','').startswith(registry[item.originalname]+':')):
                raise pytest.UsageError(f'Unregistered expected failure: {item.nodeid}; audit/review required')
        if name in fast_files:
            item.add_marker(pytest.mark.fast)
        if item.originalname in synthetic_training or name=='test_predictions_ui.py':
            item.add_marker(pytest.mark.slow)
        if name=='test_demo_ingestion.py':
            item.add_marker(pytest.mark.dem)
        if not item.get_closest_marker('fast'):
            item.add_marker(pytest.mark.integration)


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch,tmp_path,request):
    monkeypatch.setenv('CS2_DB',str(tmp_path/'isolated.db'))
    monkeypatch.setenv('CS2_LIVE_FORECAST_DB',str(tmp_path/'live_forecasts.sqlite'))
    monkeypatch.setenv('CS2_ARTIFACTS',str(tmp_path/'artifacts'))
    monkeypatch.setenv('PANDASCORE_TOKEN','')
    monkeypatch.setenv('STREAMLIT_BROWSER_GATHER_USAGE_STATS','false')
    def deny(*args,**kwargs):
        raise AssertionError('Network access forbidden in tests; inject a fake HTTP client')
    original_connect,original_pair=socket.socket.connect,socket.socketpair
    ipc=threading.local()
    def guarded_connect(client,address):
        # Windows implements stdlib socketpair using a private loopback pair.
        # Only this synchronous, same-thread creation is allowed, not localhost HTTP.
        if getattr(ipc,'creating_pair',False) and isinstance(address,tuple) and address[0] in ('127.0.0.1','::1'):
            return original_connect(client,address)
        return deny()
    def internal_pair(*args,**kwargs):
        previous=getattr(ipc,'creating_pair',False)
        ipc.creating_pair=True
        try:
            return original_pair(*args,**kwargs)
        finally:
            ipc.creating_pair=previous
    monkeypatch.setattr(socket.socket,'connect',guarded_connect)
    monkeypatch.setattr(socket,'socketpair',internal_pair)
    monkeypatch.setattr(socket,'create_connection',deny)
    if request.node.get_closest_marker('fast'):
        from sklearn.linear_model import LogisticRegression
        from catboost import CatBoostClassifier
        from cs2_predictor.symmetric import SymmetricBaselineClassifier
        from cs2_predictor.symmetric_v3 import SymmetricBaselineClassifierV3
        def no_fit(*args,**kwargs):
            raise AssertionError('Classifier fitting forbidden in fast checks')
        for cls in (LogisticRegression,CatBoostClassifier,SymmetricBaselineClassifier,SymmetricBaselineClassifierV3):
            monkeypatch.setattr(cls,'fit',no_fit)

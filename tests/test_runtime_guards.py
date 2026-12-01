import socket
import pytest
from cs2_predictor.db import database

pytestmark=pytest.mark.fast


def test_network_guard_is_active():
    with pytest.raises(AssertionError,match='Network access forbidden'):
        socket.create_connection(('example.org',443))


def test_internal_socketpair_for_asyncio_is_allowed():
    left,right=socket.socketpair()
    try:
        right.send(b'local-ipc')
        assert left.recv(9)==b'local-ipc'
    finally:
        left.close()
        right.close()


def test_arbitrary_loopback_connections_remain_forbidden():
    with socket.socket() as client:
        with pytest.raises(AssertionError,match='Network access forbidden'):
            client.connect(('127.0.0.1',12345))


def test_default_database_is_temporary_and_consistent(tmp_path):
    from sqlalchemy import text
    with database()() as s:
        listed=s.execute(text('PRAGMA database_list')).all()
        assert all(str(tmp_path) in p for _,_,p in listed if p)
        assert s.execute(text('PRAGMA foreign_key_check')).all()==[]


def test_fast_mode_prevents_classifier_training():
    from sklearn.linear_model import LogisticRegression
    with pytest.raises(AssertionError,match='Classifier fitting forbidden'):
        LogisticRegression().fit([[0],[1]],[0,1])

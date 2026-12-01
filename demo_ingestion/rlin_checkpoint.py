"""Durable derived JSON reports backed by a single-writer SQLite checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile


def durable_json(path, value):
    path=Path(path)
    data=json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False).encode('utf-8')
    fd,name=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.',suffix='.tmp')
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        if json.loads(Path(name).read_bytes())!=value:
            raise ValueError('JSON verification failed')
        os.replace(name,path)
    finally:
        if Path(name).exists():Path(name).unlink()


class Checkpoint:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
    def __enter__(self):
        self.lock=(self.root/'checkpoint.lock').open('a+b')
        self.lock.seek(0);self.lock.write(b'0');self.lock.flush();self.lock.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.lock.close();raise RuntimeError('Checkpoint writer already active') from None
        self.db=sqlite3.connect(self.root/'processing_checkpoint.sqlite')
        self.db.execute('pragma synchronous=FULL')
        self.db.execute('create table if not exists checkpoint(id text primary key, schema_version integer not null, body text not null, digest text not null)')
        self.db.commit()
        return self
    def __exit__(self,*args):
        self.db.close();self.lock.close()
    def put(self,key,value):
        body=json.dumps(value,sort_keys=True,allow_nan=False)
        with self.db:
            self.db.execute('insert or replace into checkpoint values(?,?,?,?)',(key,1,body,hashlib.sha256(body.encode()).hexdigest()))
    def export(self):
        result={}
        for key,version,body,digest in self.db.execute('select * from checkpoint order by id'):
            if version!=1 or hashlib.sha256(body.encode()).hexdigest()!=digest:
                raise ValueError('Checkpoint integrity failure')
            result[key]=json.loads(body)
        durable_json(self.root/'processing_manifest.json',result)
        durable_json(self.root/'processing_progress.json',dict(schema_version=1,processed=len(result),
            qc_passed=sum(bool(r.get('event_qc_passed')) for r in result.values()),
            quarantined=sum(not r.get('event_qc_passed',False) for r in result.values()),
            processing_errors=sum('processing_error' in r for r in result.values())))
        return result

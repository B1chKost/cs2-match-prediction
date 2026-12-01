"""Immutable prospective journal; no production writes or automatic updates."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from .quality import aware


def canonical(payload):
    return json.dumps(payload,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')


class ImmutableJournal:
    def __init__(self,root):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)

    def path(self,key):
        return self.root/(hashlib.sha256(key.encode()).hexdigest()+'.json')

    def put(self,key,payload):
        data=canonical(payload)
        envelope=dict(key=key,sha256=hashlib.sha256(data).hexdigest(),payload=payload)
        destination=self.path(key)
        temporary=None
        try:
            with tempfile.NamedTemporaryFile(dir=self.root,prefix='.pending-',delete=False) as out:
                temporary=Path(out.name)
                out.write(canonical(envelope))
                out.flush()
                os.fsync(out.fileno())
            # Atomic exclusive publication. A concurrent writer can never replace
            # an existing record; unlike os.replace this fails if it exists.
            os.link(temporary,destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return destination

    def read(self,path):
        envelope=json.loads(Path(path).read_text(encoding='utf-8'))
        if hashlib.sha256(canonical(envelope['payload'])).hexdigest()!=envelope['sha256']:
            raise ValueError('Prospective record checksum mismatch')
        if Path(path).name!=self.path(envelope['key']).name:
            raise ValueError('Prospective record key mismatch')
        return envelope['payload']


def validate_prediction(record):
    at=aware(record['as_of'])
    target=record['target']
    if (target.get('status')!='not_started' or target.get('winner') is not None or target.get('end') is not None
            or at>=aware(target['start'])):
        raise ValueError('Prospective prediction requires an unresolved future target')
    if aware(record['source']['available_at'])>=at:
        raise ValueError('Source data was not available before prediction')
    completed=aware(record.get('prediction_completed_at',record['as_of']))
    if completed<at or completed>=aware(target['start']):
        raise ValueError('Prediction completed outside the pre-match interval')
    if not record.get('probabilities'):
        raise ValueError('Missing model probabilities')
    for row in record['probabilities'].values():
        try:
            a,b=float(row['a']),float(row['b'])
        except (TypeError,ValueError) as exc:
            raise ValueError('Invalid probabilities') from exc
        if not all(math.isfinite(p) and 0<=p<=1 for p in (a,b)) or abs(a+b-1)>1e-12:
            raise ValueError('Invalid probabilities')
        if not row.get('model_version') or aware(row['created_at'])>at:
            raise ValueError('Model version unavailable at prediction time')


def write_prediction_once(journal,key,builder):
    path=journal.path(key)
    if path.exists():
        journal.read(path)
        return path,False
    payload=builder()
    validate_prediction(payload)
    try:
        return journal.put(key,payload),True
    except FileExistsError:
        journal.read(path)
        return path,False

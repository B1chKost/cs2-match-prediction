"""Independent shadow watcher; existing control journal is read-only."""
import argparse
import csv
import io
import json
from pathlib import Path
import time

import joblib
import pandas as pd

from app.odds_import import FIELDS,parse_quote_csv,quote_template
from cs2_predictor.prospective import ImmutableJournal,write_prediction_once,canonical
from cs2_predictor.quality import aware
from cs2_predictor.ingest import normalize,timestamp
from demo_ingestion.rlin import atomic_json
from scripts.vrs_prospective import ForecastNotDue,build_prediction,select_quote,settlement
from scripts.vrs_observations import capture_vrs
from cs2_predictor.maps import name_key
from scripts.native_baseline_models import rich_replay
from scripts.baseline_research_models import apply_policy
from scripts.run_baseline_research import sha
from scripts.run_map_native_missing import read

ROOT=Path(__file__).resolve().parents[1]


class Sidecar:
    def __init__(self,study,journal,clock=None):
        self.study,self.root=Path(study).resolve(),Path(journal).resolve()
        self.clock=clock or (lambda:pd.Timestamp.now(tz='UTC'))
        self.protocol=read(self.study/'protocol.json');self.source=Path(self.protocol['baseline_journal']).resolve()
        if not all((self.source/name).is_dir() for name in ('predictions','outcomes')):
            raise ValueError('Existing read-only control journal is required')
        if not self.root.is_relative_to(ROOT/'data/prospective_vrs') or self.root.is_relative_to(self.source):
            raise ValueError('Use an independent VRS journal')
        self.manifest=read(self.protocol['candidate_manifest']);self.candidate_id=self.manifest['candidate_id']
        self.identity=read(self.study/'identity_map.json')
        self.teams=read(self.study/'source_teams.json');self.ids={r['source_key']:r['id'] for r in self.teams}
        self.verify()
        binding={name:sha(self.study/(name+'.json')) for name in ('protocol','runtime_hashes','identity_map','source_teams')}
        identity=ImmutableJournal(self.root/'identity')
        try:identity.put('study',binding)
        except FileExistsError:
            if identity.read(identity.path('study'))!=binding:raise ValueError('Journal belongs to another VRS study')
        for name in ('predictions','outcomes','missed','quotes','diagnostics','vrs_snapshots'):
            setattr(self,name,ImmutableJournal(self.root/name))
        snapshot=read(self.manifest['vrs_snapshot']['path'])
        key='initial:'+self.manifest['vrs_snapshot']['sha256']
        try:self.vrs_snapshots.put(key,dict(snapshot=snapshot,source='frozen_observed_snapshot'))
        except FileExistsError:self.vrs_snapshots.read(self.vrs_snapshots.path(key))
        self.model=joblib.load(self.manifest['artifacts']['vrs_scalar']['path'])

    def verify(self):
        if sha(self.protocol['candidate_manifest'])!=self.protocol['candidate_manifest_sha256']:
            raise ValueError('Frozen candidate manifest changed')
        for row in self.manifest['artifacts'].values():
            if sha(row['path'])!=row['sha256']:raise ValueError('Frozen model changed')
        snap=self.manifest['vrs_snapshot']
        if sha(snap['path'])!=snap['sha256']:raise ValueError('Frozen observed snapshot changed')
        for mapping in (self.manifest['code_hashes'],read(self.study/'runtime_hashes.json')):
            for path,digest in mapping.items():
                if sha(path)!=digest:raise ValueError('Frozen inference code changed: '+path)
        if self.protocol.get('baseline_study'):
            study=Path(self.protocol['baseline_study'])
            if sha(study/'protocol.json')!=self.protocol['baseline_protocol_sha256'] or sha(study/'artifact_hashes.json')!=self.protocol['baseline_artifact_manifest_sha256']:
                raise ValueError('Frozen control identity changed')
            for name,digest in read(study/'artifact_hashes.json').items():
                if sha(study/name)!=digest:raise ValueError('Frozen control artifact changed')
            for path,digest in read(study/'runtime_hashes.json').items():
                if sha(path)!=digest:raise ValueError('Frozen control runtime changed')
            for old,new in [('series_bo.joblib','old_series_bo'),('series_cb.joblib','old_rich_cb')]:
                if sha(study/old)!=self.manifest['artifacts'][new]['sha256']:
                    raise ValueError('Candidate control differs from source study')

    def team(self,external):
        return self.ids.get('pandascore:'+str(external),-int(external))

    def canonical_team(self,team):
        key=next((r['source_key'] for r in self.teams if r['id']==team),'pandascore:'+str(-int(team)))
        return self.identity.get(key,key)

    def normalized_target(self,raw,seen):
        r=normalize(raw,'pandascore')
        return dict(id=-int(r['id']),source_key='pandascore:'+str(r['id']),team_a=self.team(r['team_a_id']),team_b=self.team(r['team_b_id']),
            winner=self.team(r['winner_id']) if r.get('winner_id') else None,start=timestamp(r['start']),end=timestamp(r['end']) if r.get('end') else None,
            status=r['status'],best_of=r['best_of'],tier=str(raw.get('tournament',{}).get('tier') or '').upper(),available_at=seen)

    def snapshots(self):
        return [self.vrs_snapshots.read(p)['snapshot'] for p in (self.root/'vrs_snapshots').glob('*.json')]

    def quote_rows(self):
        return [self.quotes.read(p) for p in (self.root/'quotes').glob('*.json')]

    def tick(self):
        self.verify();at=aware(self.clock())
        if sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())>self.protocol['max_journal_bytes']:
            raise ValueError('VRS journal disk budget exhausted')
        reference=ImmutableJournal(self.source/'predictions');old_outcomes=ImmutableJournal(self.source/'outcomes')
        added=settled=0
        for path in (self.source/'predictions').glob('*.json'):
            envelope=read(path);baseline=reference.read(path)
            key=self.candidate_id+':'+baseline['target']['source_key']
            if self.predictions.path(key).exists() or self.missed.path(key).exists():continue
            try:
                quote=select_quote(self.quote_rows(),baseline['target'],baseline['as_of'])
            except ValueError as exc:
                quote=dict(status='invalid_or_ambiguous_quote',p=None,reason=str(exc))
            try:
                payload=build_prediction(baseline,clock=self.clock,model=self.model,snapshots=self.snapshots(),canonical_team=self.canonical_team,
                    window=self.protocol['window'],candidate_id=self.candidate_id,frozen_at=self.protocol['frozen_at'],source_path=str(path),market=quote)
            except ForecastNotDue as exc:
                self.missed.put(key,dict(observed_at=at.isoformat(),reference_key=envelope['key'],reason=str(exc),primary=False));continue
            payload['baseline_reference'].update(key=envelope['key'],sha256=sha(path))
            _,created=write_prediction_once(self.predictions,key,lambda:payload);added+=int(created)
        for path in (self.root/'predictions').glob('*.json'):
            envelope=read(path);prediction=self.predictions.read(path);key=envelope['key']
            old=old_outcomes.path(prediction['baseline_reference']['key'])
            if self.outcomes.path(key).exists() or not old.exists():continue
            result=old_outcomes.read(old)
            if aware(result['observed_at'])>at:continue
            payload=settlement(prediction,result['result'],result['observed_at'],self.protocol['window'])
            payload['baseline_outcome_sha256']=sha(old)
            self.outcomes.put(key,payload);settled+=1
        status=dict(at=at.isoformat(),new_predictions=added,new_outcomes=settled,
            primary_predictions=len(list((self.root/'predictions').glob('*.json'))),outcomes=len(list((self.root/'outcomes').glob('*.json'))),
            missed=len(list((self.root/'missed').glob('*.json'))),observed_quotes=len(list((self.root/'quotes').glob('*.json'))),
            candidate_id=self.candidate_id,window=self.protocol['window'],new_fits=0,new_pandascore_requests=0,publishable=False)
        atomic_json(self.root/'status.json',status)
        return status

    def refresh_vrs(self,fetch=None):
        self.verify()
        aliases={}
        for s in self.snapshots():
            for team,row in s['teams'].items():aliases.setdefault(name_key(row['name']),set()).add(team)
        for t in self.teams:
            aliases.setdefault(name_key(t['name']),set()).add(self.identity.get(t['source_key'],t['source_key']))
        if fetch is None:
            import requests
            fetch=lambda url:requests.get(url,timeout=(10,30),stream=True,allow_redirects=False)
        return capture_vrs(self.root,aliases,clock=self.clock,fetch=fetch,max_requests=self.protocol.get('max_vrs_requests',64))

    def template(self,match_id):
        cache=read(self.source/'cache.json');now=aware(self.clock())
        if aware(cache['available_at'])>=now:raise ValueError('Fixture source not available')
        for raw in cache['upcoming']:
            if 'pandascore:'+str(raw['id'])!=match_id:continue
            target=self.normalized_target(raw,cache['available_at'])
            if target['status']!='not_started' or target['winner'] is not None or aware(target['start'])<=now:
                raise ValueError('Template requires an unresolved future match')
            names={self.team(o['opponent']['id']):o['opponent']['name'] for o in raw['opponents']}
            return quote_template(match_id,names[target['team_a']],names[target['team_b']],target['best_of'])
        raise ValueError('Source match is absent from current upcoming fixtures')

    def import_quotes(self,path):
        content=Path(path).read_bytes()
        if len(content)>100000:raise ValueError('CSV exceeds100KB')
        reader=csv.DictReader(io.StringIO(content.decode('utf-8-sig')))
        if reader.fieldnames!=list(FIELDS):raise ValueError('Use the existing manual quote CSV template')
        rows=list(reader)
        if not rows or len(rows)>500:raise ValueError('Require1..500 quote rows')
        now=aware(self.clock());cache=read(self.source/'cache.json')
        if aware(cache['available_at'])>=now:raise ValueError('Fixture capture not yet available')
        fixtures={str(r['id']):r for r in cache['upcoming']};prepared=[]
        import hashlib
        file_sha=hashlib.sha256(content).hexdigest()
        for row in rows:
            key=row['match_id'].strip();external=key.removeprefix('pandascore:')
            if not key.startswith('pandascore:') or external not in fixtures:raise ValueError('Unknown upcoming source match')
            raw=fixtures[external];target=self.normalized_target(raw,cache['available_at'])
            if target['status']!='not_started' or target['winner'] is not None or target['end'] is not None:raise ValueError('Target is resolved')
            names={self.team(o['opponent']['id']):o['opponent']['name'] for o in raw['opponents']}
            quote=parse_quote_csv(content,match_id=key,team_a=names[target['team_a']],team_b=names[target['team_b']],best_of=target['best_of'],as_of=now,start=target['start'])
            quote_key=file_sha+':'+key
            prepared.append((quote_key,dict(**quote,quote_key=quote_key,match_id=key,team_a=target['team_a'],team_b=target['team_b'],best_of=target['best_of'],
                market='series_winner',received_at=now.isoformat(),csv_sha256=file_sha)))
        added=0
        for key,payload in prepared:
            try:self.quotes.put(key,payload);added+=1
            except FileExistsError:self.quotes.read(self.quotes.path(key))
        return dict(imported=added,received_at=now.isoformat(),primary_rule='Receipt and capture must precede forecast cutoff; cannot attach late quotes retroactively')

    def smoke(self):
        self.verify();cache=read(self.source/'cache.json');at=aware(self.clock())
        if aware(cache['available_at'])>=at:raise ValueError('Smoke source not yet available')
        inputs=read(Path(self.protocol['baseline_study'])/'inputs.json')
        observed=read(self.source/'observed_results.json') if (self.source/'observed_results.json').exists() else {}
        local={r['source_key']:r for r in inputs['local']}
        local.update({k:r for k,r in observed.items() if aware(r['available_at'])<at})
        local=[r for r in local.values() if r.get('end') and aware(r['end'])<at]
        bo=joblib.load(self.manifest['artifacts']['old_series_bo']['path']);cb=joblib.load(self.manifest['artifacts']['old_rich_cb']['path'])
        candidates=[]
        for raw in cache['upcoming']:
            try:target=self.normalized_target(raw,cache['available_at'])
            except (ValueError,KeyError,TypeError):continue
            if target['status']=='not_started' and target['winner'] is None and target['end'] is None and target['best_of'] in (1,3,5) and target['tier'] in ('S','A','B') and aware(target['start'])>at:
                candidates.append(target)
        if not candidates:raise ValueError('No unresolved future source target for smoke')
        # Prefer known source IDs for a useful diagnostic; never inspect outcomes.
        snap=self.snapshots()[0]
        candidates.sort(key=lambda t:sum(self.canonical_team(t[k]) in snap['teams'] for k in ('team_a','team_b')),reverse=True)
        target=candidates[0];asof=aware(self.clock()).isoformat()
        probe={**target,'id':-900000001,'start':asof,'end':'2099-01-01T00:00Z','winner':target['team_a'],'status':'finished'}
        cbframe=rich_replay([*inputs['cb_early'],*local,probe]).set_index('id').loc[[-900000001]]
        btframe=rich_replay([*inputs['early'],*local,probe]).set_index('id').loc[[-900000001]].assign(team_a=target['team_a'],team_b=target['team_b'])
        p=float((cb.predict(cbframe)[0]+apply_policy(bo.predict(btframe),btframe,'smooth')[0])/2)
        baseline=dict(as_of=asof,prediction_completed_at=aware(self.clock()).isoformat(),target=target,study_id='live-smoke-only',
            source=dict(available_at=cache['available_at'],path=str(self.source/'cache.json')),
            probabilities={'series':dict(a=p,b=1-p,model_version='frozen-control-smoke',created_at=self.protocol['frozen_at'])})
        # Smoke uses a separate diagnostic horizon/window and is never a primary record.
        smoke_window={**self.protocol['window'],'start':at.isoformat(),'end':(at+pd.Timedelta(days=30)).isoformat(),
                      'tolerance_seconds':30*86400}
        record=build_prediction(baseline,clock=self.clock,model=self.model,snapshots=self.snapshots(),canonical_team=self.canonical_team,
            window=smoke_window,candidate_id=self.candidate_id,frozen_at=self.protocol['frozen_at'],source_path=str(self.source/'cache.json'))
        record['primary']=False;record['scope']='diagnostic_smoke_not_evaluation'
        destination=self.diagnostics.put('smoke:'+record['as_of'],record)
        return dict(path=str(destination),primary=False,target=target['source_key'],p_control=p,p_candidate=record['probabilities']['series']['a'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--journal',type=Path,required=True)
    p.add_argument('--once',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--import-quotes',type=Path);p.add_argument('--refresh-vrs',action='store_true')
    p.add_argument('--template-id');p.add_argument('--template-output',type=Path)
    args=p.parse_args();collector=Sidecar(args.study,args.journal)
    if args.template_id:
        if not args.template_output:p.error('--template-output is required')
        with args.template_output.open('x',encoding='utf-8',newline='') as out:out.write(collector.template(args.template_id))
        print(json.dumps(dict(template=str(args.template_output))),flush=True);return
    if args.import_quotes:print(json.dumps(collector.import_quotes(args.import_quotes)),flush=True);return
    if args.smoke:print(json.dumps(collector.smoke()),flush=True);return
    if args.refresh_vrs:print(json.dumps(collector.refresh_vrs()),flush=True);return
    if args.once:print(json.dumps(collector.tick()),flush=True);return
    while aware(collector.clock())<aware(collector.protocol['window']['end']):
        if (collector.root/'STOP').exists():print('Stopped by independent STOP file',flush=True);return
        if collector.protocol.get('network_enabled'):
            result=collector.refresh_vrs()
            if result['status']!='not_due':print(json.dumps(dict(vrs_observation=result)),flush=True)
        print(json.dumps(collector.tick()),flush=True);time.sleep(collector.protocol['loop_seconds'])


if __name__=='__main__':main()

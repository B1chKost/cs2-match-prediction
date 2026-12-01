"""Bounded model-only prospective collector; market access is explicitly missing."""
from datetime import datetime,timezone
from pathlib import Path
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from cs2_predictor.ingest import PandaScore,normalize,timestamp
from cs2_predictor.prospective import ImmutableJournal,write_prediction_once
from demo_ingestion.rlin import atomic_json
from scripts.dual_study import prediction_due
from scripts.native_baseline_models import rich_replay
from scripts.baseline_research_models import apply_policy
from scripts.map_native_models import partial_map_features
from scripts.map_source_aggregates import source_adr_features
from cs2_predictor.maps import combined_features
from scripts.run_map_native_missing import read
from scripts.run_baseline_research import ROOT,sha


def clock():return pd.Timestamp.now(tz='UTC')


class Collector:
    def __init__(self,study,journal,client=None):
        self.study,self.root=Path(study).resolve(),Path(journal).resolve()
        if not self.root.is_relative_to(ROOT/'data/prospective_dual'):raise ValueError('Use a separate dual journal')
        self.root.mkdir(parents=True,exist_ok=True)
        self.protocol=read(self.study/'protocol.json');self.inputs=read(self.study/'inputs.json')
        identity=dict(protocol_sha256=sha(self.study/'protocol.json'),artifacts_sha256=sha(self.study/'artifact_hashes.json'))
        binding=ImmutableJournal(self.root/'identity');bound=binding.path('study')
        try:binding.put('study',identity)
        except FileExistsError:
            if binding.read(bound)!=identity:raise ValueError('Journal belongs to another study')
        self.study_id=identity['protocol_sha256'][:16]
        self.ids={r['source_key']:r['id'] for r in self.inputs['teams']}
        self.external={r['id']:r['source_key'] for r in self.inputs['teams']}
        self.client=client
        self.predictions=ImmutableJournal(self.root/'predictions');self.outcomes=ImmutableJournal(self.root/'outcomes')
        self.sources=ImmutableJournal(self.root/'sources')
        self.bo=joblib.load(self.study/'series_bo.joblib');self.cb=joblib.load(self.study/'series_cb.joblib')
        self.map_cb=joblib.load(self.study/'map_cb.joblib')

    def verify(self):
        for name,h in read(self.study/'artifact_hashes.json').items():
            if sha(self.study/name)!=h:raise ValueError('Frozen study artifact changed: '+name)
        for path,h in read(self.study/'runtime_hashes.json').items():
            if sha(path)!=h:raise ValueError('Frozen inference runtime changed: '+str(path))

    def team(self,value):
        key='pandascore:'+str(value)
        return self.ids.get(key,-int(value))

    def canonical_team(self,value):
        key=self.external.get(value,'pandascore:'+str(-value))
        return self.inputs['canonical_teams'].get(key,key)

    def normalized(self,raw,seen):
        r=normalize(raw,'pandascore');a,b=self.team(r['team_a_id']),self.team(r['team_b_id'])
        if a==b or r.get('best_of') not in (1,3,5):raise ValueError('Invalid teams/BO')
        winner=self.team(r['winner_id']) if r.get('winner_id') else None
        if winner is not None and winner not in (a,b):raise ValueError('Invalid winner')
        return dict(id=-int(r['id']),source_key='pandascore:'+str(r['id']),team_a=a,team_b=b,winner=winner,
            start=timestamp(r['start']),end=timestamp(r['end']) if r.get('end') else None,status=r['status'],best_of=r['best_of'],
            tier=str(raw.get('tournament',{}).get('tier') or '').upper(),available_at=seen)

    def capture(self):
        cache=self.root/'cache.json'
        current=read(cache) if cache.exists() else None
        if current and (clock()-pd.Timestamp(current['available_at'])).total_seconds()<self.protocol['source_poll_seconds']:return current
        calls=read(self.root/'network_state.json')['calls'] if (self.root/'network_state.json').exists() else 0
        if calls+2>self.protocol['max_source_requests']:raise ValueError('Study source request budget exhausted')
        if self.client is None:self.client=PandaScore()
        # Count attempts before making requests, including an interrupted capture.
        atomic_json(self.root/'network_state.json',dict(calls=calls+2))
        past=self.client.request('csgo/matches/past',{'per_page':100,'sort':'-begin_at','page':1})
        upcoming=self.client.request('csgo/matches/upcoming',{'per_page':100,'sort':'begin_at','page':1})
        seen=clock().isoformat();capture=dict(available_at=seen,past=past,upcoming=upcoming)
        key='pandascore:'+seen
        path=self.sources.put(key,capture)
        capture['source_path']=str(path);atomic_json(cache,capture)
        return capture

    def tick(self,smoke=False):
        self.verify()
        size=sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
        if size>self.protocol['max_storage_bytes']:raise ValueError('Study disk budget exhausted')
        capture=self.capture();seen=capture['available_at']
        statepath=self.root/'observed_results.json'
        observed=read(statepath) if statepath.exists() else {}
        errors=[]
        for raw in capture['past']:
            try:r=self.normalized(raw,seen)
            except (ValueError,KeyError,TypeError) as e:errors.append(type(e).__name__);continue
            if r['status']=='finished' and r['winner'] is not None and r['end'] and pd.Timestamp(r['start'])<pd.Timestamp(r['end'])<clock():
                if r['source_key'] not in observed or {k:v for k,v in r.items() if k!='available_at'}!={k:v for k,v in observed[r['source_key']].items() if k!='available_at'}:
                    observed[r['source_key']]=r
        atomic_json(statepath,observed)
        at=clock();history={r['source_key']:r for r in self.inputs['local']}
        history.update({k:r for k,r in observed.items() if pd.Timestamp(r['available_at'])<at})
        local=[r for r in history.values() if r.get('end') and pd.Timestamp(r['end'])<at]
        added=0;smoke_done=False;eligible_count=0
        for raw in capture['upcoming']:
            try:target=self.normalized(raw,seen)
            except (ValueError,KeyError,TypeError) as e:errors.append(type(e).__name__);continue
            if target['tier'] not in ('S','A','B') or target['source_key'] in observed:continue
            now=clock()
            unresolved=target['status']=='not_started' and target['winner'] is None and target['end'] is None and pd.Timestamp(target['start'])>now
            if not unresolved:continue
            due=prediction_due(target,now,self.protocol['window'])
            if not due and not (smoke and not smoke_done):continue
            eligible_count+=int(due)
            key=self.study_id+':'+target['source_key']
            if due and self.predictions.path(key).exists():continue
            asof=clock().isoformat()
            probe={**target,'id':-900000001,'start':asof,'end':'2099-01-01T00:00Z','winner':target['team_a'],'status':'finished'}
            # Future-dated update keeps the snapshot probe out of all actual histories.
            cbframe=rich_replay([*self.inputs['cb_early'],*local,probe]).set_index('id').loc[[-900000001]]
            btframe=rich_replay([*self.inputs['early'],*local,probe]).set_index('id').loc[[-900000001]]
            btframe=btframe.assign(team_a=target['team_a'],team_b=target['team_b'])
            series=float((self.cb.predict(cbframe)[0]+apply_policy(self.bo.predict(btframe),btframe,'smooth')[0])/2)
            canonical_a,canonical_b=self.canonical_team(target['team_a']),self.canonical_team(target['team_b'])
            map_history=list(self.inputs['map_records'])
            for r in [*self.inputs['early'],*local]:
                map_history.append(dict(id=r['source_key'],series_id=r['source_key'],source_kind='pandascore',map_name=None,
                    team_a=self.canonical_team(r['team_a']),team_b=self.canonical_team(r['team_b']),team_a_win=int(r['winner']==r['team_a']),
                    start=r['start'],ended_at=r['end'],available_at=r.get('available_at') or self.inputs['available_at']))
            maps=[]
            for name in self.map_cb.maps_:
                row=dict(id=key+':'+name,series_id=target['source_key'],start=asof,team_a=canonical_a,team_b=canonical_b,map_name=name)
                row['features']={**combined_features(row,map_history),**partial_map_features(row,map_history),**source_adr_features(row,map_history)}
                row['schema']=self.map_cb.schema_;maps.append(row)
            latent=float(self.bo.predict(btframe.assign(best_of=1))[0]);map_p=(self.map_cb.predict(maps)+latent)/2
            probabilities={'series':dict(a=series,b=1-series,model_version=self.study_id+':series',created_at=self.protocol['frozen_at'])}
            probabilities.update({r['map_name']:dict(a=float(p),b=float(1-p),model_version=self.study_id+':conditional-map',created_at=self.protocol['frozen_at']) for r,p in zip(maps,map_p)})
            payload=dict(as_of=asof,prediction_completed_at=clock().isoformat(),target=target,
                study_id=self.study_id,artifact_manifest_sha256=sha(self.study/'artifact_hashes.json'),
                source=dict(available_at=seen,path=capture['source_path']),probabilities=probabilities,
                market=dict(status='missing_full_market_access',p=None),veto=dict(status='unavailable'),lineups=dict(status='unavailable'),
                map_scope='conditional_before_veto_not_confirmed_played_maps',history_last_observed_at=seen)
            if due:
                _,created=write_prediction_once(self.predictions,key,lambda:payload);added+=int(created)
            else:
                from cs2_predictor.prospective import validate_prediction
                validate_prediction(payload);atomic_json(self.root/'smoke.json',dict(primary=False,**payload));smoke_done=True
        settled=0
        for path in (self.root/'predictions').glob('*.json'):
            envelope=read(path);prediction=self.predictions.read(path);key=envelope['key']
            result=observed.get(prediction['target']['source_key'])
            if result and not self.outcomes.path(key).exists():
                self.outcomes.put(key,dict(observed_at=clock().isoformat(),result=result,
                    y=int(result['winner']==prediction['target']['team_a']),
                    eligible_pre_start=pd.Timestamp(prediction['prediction_completed_at'])<pd.Timestamp(result['start']),
                    market_p=None,map_outcomes=None));settled+=1
        status=dict(at=clock().isoformat(),new_predictions=added,eligible_targets=eligible_count,new_outcomes=settled,
            current_primary_predictions=len(list((self.root/'predictions').glob('*.json'))),source_rows_rejected=len(errors),
            window=self.protocol['window'],market_status='missing_full_market_access',smoke_completed=smoke_done,
            publishable=False)
        atomic_json(self.root/'status.json',status);return status


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--study',type=Path,required=True);parser.add_argument('--journal',type=Path,required=True)
    parser.add_argument('--once',action='store_true');parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    collector=Collector(args.study,args.journal)
    if args.once:print(json.dumps(collector.tick(args.smoke)),flush=True);return
    while clock()<pd.Timestamp(collector.protocol['window']['end']):
        if (collector.root/'STOP').exists():print('Stopped by STOP file',flush=True);return
        print(json.dumps(collector.tick()),flush=True)
        time.sleep(collector.protocol['loop_seconds'])


if __name__=='__main__':main()

"""Independent Top60 team cohort. Frozen models; source journals are read-only."""
import argparse
import base64
import gzip
import hashlib
import json
import math
from pathlib import Path
import time

import joblib
import pandas as pd

from cs2_predictor.prospective import ImmutableJournal, canonical, validate_prediction, write_prediction_once
from cs2_predictor.quality import aware
from demo_ingestion.rlin import atomic_json
from scripts.baseline_research_models import apply_policy
from scripts.dual_study import prediction_due
from scripts.native_baseline_models import rich_replay
from scripts.run_baseline_research import sha
from scripts.run_map_native_missing import read
from scripts.vrs_prospective import ForecastNotDue, build_prediction, select_quote, settlement
from scripts.vrs_prospective_watch import Sidecar

ROOT=Path(__file__).resolve().parents[1]


def focus_snapshot(target,snapshots,cutoff,canonical_team):
    at=aware(cutoff)
    available=[s for s in snapshots if aware(s['captured_at'])<at and aware(s['nominal_date'])<=at]
    available.sort(key=lambda s:(aware(s['nominal_date']),aware(s['captured_at'])),reverse=True)
    selected=available[0] if available else None
    result=dict(eligible=False,rank_a=None,rank_b=None,snapshot_captured_at=selected['captured_at'] if selected else None,
        snapshot_nominal_date=selected['nominal_date'] if selected else None,rule='at_least_one_known_VRS_rank1_to60')
    for side in ('a','b'):
        team=canonical_team(target['team_'+side]);row=selected['teams'].get(team) if selected else None
        rank=row.get('rank') if row else None
        if isinstance(rank,(int,float)) and not isinstance(rank,bool) and math.isfinite(rank) and rank>=1 and int(rank)==rank:
            result['rank_'+side]=int(rank)
    result['eligible']=any(result['rank_'+side] is not None and result['rank_'+side]<=60 for side in ('a','b'))
    return result


def source_envelope(path):
    """Verify an existing immutable envelope without creating a source directory."""
    path=Path(path);envelope=read(path)
    if (hashlib.sha256(canonical(envelope['payload'])).hexdigest()!=envelope['sha256']
            or path.name!=hashlib.sha256(envelope['key'].encode()).hexdigest()+'.json'):
        raise ValueError('Source journal integrity failure')
    return envelope['payload']


class FocusCollector(Sidecar):
    """Reuse frozen normalization/verification/CSV contracts; independent constructor/tick."""
    def __init__(self,study,journal,clock=None):
        self.study,self.root=Path(study).resolve(),Path(journal).resolve()
        self.clock=clock or (lambda:pd.Timestamp.now(tz='UTC'))
        self.protocol=read(self.study/'protocol.json');self.source=Path(self.protocol['baseline_journal']).resolve()
        self.vrs_source=Path(self.protocol['vrs_journal']).resolve()
        if (not self.root.is_relative_to(ROOT/'data/prospective_focus') or self.root.is_relative_to(self.source)
                or self.root.is_relative_to(self.vrs_source)):
            raise ValueError('Use an independent Top60 journal')
        if not (self.source/'cache.json').is_file() or not (self.vrs_source/'vrs_snapshots').is_dir():
            raise ValueError('Existing cached fixtures and observed VRS source required')
        if aware(self.protocol['frozen_at'])>=aware(self.protocol['window']['start']):
            raise ValueError('Top60 study must be frozen before the independent window')
        self.manifest=read(self.protocol['candidate_manifest']);self.candidate_id=self.manifest['candidate_id']
        self.identity=read(self.study/'identity_map.json');self.teams=read(self.study/'source_teams.json')
        self.ids={r['source_key']:r['id'] for r in self.teams}
        self.verify();self.inputs=read(self.protocol['inputs_path'])
        binding={name:sha(self.study/(name+'.json')) for name in ('protocol','runtime_hashes','identity_map','source_teams')}
        identity=ImmutableJournal(self.root/'identity')
        try:identity.put('study',binding)
        except FileExistsError:
            if identity.read(identity.path('study'))!=binding:raise ValueError('Top60 journal belongs to another study')
        for name in ('predictions','outcomes','missed','quotes','diagnostics','source_contexts','source_states'):
            setattr(self,name,ImmutableJournal(self.root/name))
        self.bo=joblib.load(self.manifest['artifacts']['old_series_bo']['path'])
        self.cb=joblib.load(self.manifest['artifacts']['old_rich_cb']['path'])
        self.model=joblib.load(self.manifest['artifacts']['vrs_scalar']['path'])

    def verify(self):
        super().verify()
        if sha(self.protocol['inputs_path'])!=self.protocol['inputs_sha256']:raise ValueError('Frozen inference inputs changed')
        if self.protocol.get('vrs_source_study'):
            source=Path(self.protocol['vrs_source_study'])
            for name,digest in self.protocol['vrs_source_study_hashes'].items():
                if sha(source/name)!=digest:raise ValueError('Observed VRS source study changed')

    def snapshots(self):
        return [source_envelope(path)['snapshot'] for path in (self.vrs_source/'vrs_snapshots').glob('*.json')]

    def state(self):
        cache=read(self.source/'cache.json')
        if cache.get('source_path'):
            source_path=Path(cache['source_path']).resolve()
            if not source_path.is_relative_to(self.source/'sources'):raise ValueError('Unexpected source capture path')
            if source_envelope(source_path)!={key:value for key,value in cache.items() if key!='source_path'}:
                raise ValueError('Mutable cache differs from immutable source capture')
        elif self.protocol.get('require_capture_reference'):raise ValueError('Unproven cached fixture source')
        path=self.source/'observed_results.json';observed=read(path) if path.exists() else {}
        snapshots=self.snapshots();read_completed=aware(self.clock())
        if aware(cache['available_at'])>=read_completed:raise ValueError('Fixture capture not yet available')
        return dict(cache=cache,observed=observed,snapshots=snapshots,read_completed_at=read_completed.isoformat())

    def _history(self,state,cutoff):
        at=aware(cutoff)
        frozen_seen=self.protocol.get('inputs_available_at') or self.inputs['available_at']
        if aware(frozen_seen)>=at:raise ValueError('Frozen history inputs not available')
        history={r['source_key']:r for r in self.inputs['local']}
        history.update({key:r for key,r in state['observed'].items() if aware(r['available_at'])<at})
        def prior(rows):return [r for r in rows if r.get('end') and aware(r['end'])<at and aware(r.get('available_at') or frozen_seen)<at]
        local=prior(history.values())
        return prior(self.inputs['cb_early']),prior(self.inputs['early']),local

    def _save_context(self,key,state,cutoff):
        # Keep exact replay evidence, but avoid copying the entire growing
        # observed-results file as uncompressed JSON for every forecast.
        raw=canonical({name:value for name,value in state.items() if name!='read_completed_at'})
        digest=hashlib.sha256(raw).hexdigest();blob_key='state:'+digest
        blob=dict(encoding='gzip+base64',raw_sha256=digest,raw_bytes=len(raw),
            gzip_base64=base64.b64encode(gzip.compress(raw,mtime=0)).decode('ascii'))
        blobpath=self.source_states.path(blob_key)
        if blobpath.exists():
            if self.source_states.read(blobpath)!=blob:raise ValueError('Replay state integrity mismatch')
        else:self.source_states.put(blob_key,blob)
        context=dict(read_completed_at=state['read_completed_at'],common_information_cutoff=cutoff,
            state_path=str(blobpath),state_sha256=sha(blobpath),raw_state_sha256=digest,
            source_cache_available_at=state['cache']['available_at'])
        return self.source_contexts.put(key+':'+cutoff,context)

    def _pair(self,target,state,window):
        cutoff=aware(self.clock());focus=focus_snapshot(target,state['snapshots'],cutoff,self.canonical_team)
        if not focus['eligible']:raise ForecastNotDue('Target no longer belongs to strictly observed Top60 cohort')
        if not prediction_due(target,cutoff,window):raise ForecastNotDue('Outside Top60 forecast horizon')
        if aware(state['read_completed_at'])>=cutoff:raise ValueError('Source state not read before information cutoff')
        if any(aware(model.cutoff_)>=cutoff for model in (self.bo,self.cb,self.model)):
            raise ValueError('Model fitted after prospective cutoff')
        cb_early,early,local=self._history(state,cutoff)
        key=self.candidate_id+':'+target['source_key']
        context_path=self._save_context(key,state,cutoff.isoformat())
        probe={**target,'id':-900000001,'start':cutoff.isoformat(),'end':'2099-01-01T00:00Z','winner':target['team_a'],'status':'finished'}
        cbframe=rich_replay([*cb_early,*local,probe]).set_index('id').loc[[-900000001]]
        btframe=rich_replay([*early,*local,probe]).set_index('id').loc[[-900000001]].assign(team_a=target['team_a'],team_b=target['team_b'])
        control=float((self.cb.predict(cbframe)[0]+apply_policy(self.bo.predict(btframe),btframe,'smooth')[0])/2)
        completed=aware(self.clock())
        if not prediction_due(target,completed,window):raise ForecastNotDue('Control completed outside primary horizon')
        baseline=dict(as_of=cutoff.isoformat(),prediction_completed_at=completed.isoformat(),target=target,
            study_id=self.protocol['schema']+':control',source=dict(available_at=state['cache']['available_at'],path=str(context_path)),
            probabilities={'series':dict(a=control,b=1-control,model_version=self.candidate_id+':unchanged-control',created_at=self.protocol['frozen_at'])})
        try:quote=select_quote(self.quote_rows(),target,cutoff)
        except ValueError as exc:quote=dict(status='invalid_or_ambiguous_quote',p=None,reason=str(exc))
        record=build_prediction(baseline,clock=self.clock,model=self.model,snapshots=state['snapshots'],canonical_team=self.canonical_team,
            window=window,candidate_id=self.candidate_id,frozen_at=self.protocol['frozen_at'],source_path=str(context_path),
            market=quote)
        if not prediction_due(target,record['prediction_completed_at'],window):raise ForecastNotDue('Candidate completed outside primary horizon')
        record.update(study_id=self.protocol['schema'],control=baseline,focus=focus,primary=True,
            source_context_sha256=sha(context_path),new_API_requests=0,new_fits=0)
        validate_prediction(record);return record

    def tick(self):
        self.verify();state=self.state();at=aware(self.clock())
        if sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())>self.protocol['max_journal_bytes']:
            raise ValueError('Top60 journal disk budget exhausted')
        added=settled=0;eligible=0;rejected=0
        observed={key:r for key,r in state['observed'].items() if aware(r['available_at'])<at}
        for raw in state['cache']['upcoming']:
            try:target=self.normalized_target(raw,state['cache']['available_at'])
            except (ValueError,KeyError,TypeError):rejected+=1;continue
            if (target['source_key'] in observed or target['status']!='not_started' or target['winner'] is not None
                    or target['end'] is not None or target['best_of'] not in (1,3,5) or target['team_a']==target['team_b']):continue
            now=aware(self.clock());focus=focus_snapshot(target,state['snapshots'],now,self.canonical_team)
            if not focus['eligible']:continue
            key=self.candidate_id+':'+target['source_key']
            if self.predictions.path(key).exists():continue
            if not prediction_due(target,now,self.protocol['window']):
                start=aware(target['start']);window=self.protocol['window']
                if aware(window['start'])<=start<aware(window['end']) and (start-now).total_seconds()<1680:
                    miss=key+':'+target['start']
                    if not self.missed.path(miss).exists():self.missed.put(miss,dict(observed_at=now.isoformat(),target=target,focus=focus,reason='source first seen after forecast horizon',primary=False))
                continue
            eligible+=1
            try:record=self._pair(target,state,self.protocol['window'])
            except ForecastNotDue as exc:
                miss=key+':'+target['start']
                if not self.missed.path(miss).exists():self.missed.put(miss,dict(observed_at=aware(self.clock()).isoformat(),target=target,focus=focus,reason=str(exc),primary=False))
                continue
            _,created=write_prediction_once(self.predictions,key,lambda:record);added+=int(created)
        for path in (self.root/'predictions').glob('*.json'):
            envelope=read(path);record=self.predictions.read(path);key=envelope['key']
            result=observed.get(record['target']['source_key'])
            if not result or self.outcomes.path(key).exists():continue
            outcome=settlement(record,result,result['available_at'],self.protocol['window'])
            outcome['control_p']=record['control']['probabilities']['series']['a']
            outcome['candidate_p']=record['probabilities']['series']['a']
            self.outcomes.put(key,outcome);settled+=1
        status=dict(at=aware(self.clock()).isoformat(),new_predictions=added,new_outcomes=settled,eligible_targets=eligible,
            primary_predictions=len(list((self.root/'predictions').glob('*.json'))),outcomes=len(list((self.root/'outcomes').glob('*.json'))),
            missed=len(list((self.root/'missed').glob('*.json'))),source_rows_rejected=rejected,window=self.protocol['window'],
            cohort='at_least_one_strict_VRS_Top60_any_event_tier',new_API_requests=0,new_fits=0,publishable=False)
        atomic_json(self.root/'status.json',status);return status

    def coverage(self):
        state=self.state();now=aware(self.clock());rows=[]
        for raw in state['cache']['upcoming']:
            try:target=self.normalized_target(raw,state['cache']['available_at'])
            except (ValueError,KeyError,TypeError):continue
            if target['status']!='not_started' or target['winner'] is not None or target['end'] is not None or aware(target['start'])<=now:continue
            focus=focus_snapshot(target,state['snapshots'],now,self.canonical_team)
            rows.append(dict(source_key=target['source_key'],start=target['start'],tier=target['tier'],best_of=target['best_of'],**focus))
        return dict(observed_at=now.isoformat(),source_capture=state['cache']['available_at'],upcoming=rows,
            focus_count=sum(row['eligible'] for row in rows),focus_outside_SAB=sum(row['eligible'] and row['tier'] not in ('S','A','B') for row in rows),
            new_API_requests=0,new_fits=0,primary=False)

    def smoke(self):
        self.verify();state=self.state();now=aware(self.clock());targets=[]
        for raw in state['cache']['upcoming']:
            try:target=self.normalized_target(raw,state['cache']['available_at'])
            except (ValueError,KeyError,TypeError):continue
            if (target['status']=='not_started' and target['winner'] is None and target['end'] is None
                    and target['best_of'] in (1,3,5) and aware(target['start'])>now
                    and focus_snapshot(target,state['snapshots'],now,self.canonical_team)['eligible']):targets.append(target)
        if not targets:raise ValueError('No unresolved future Top60 source target for diagnostic')
        targets.sort(key=lambda target:(target['tier'] in ('S','A','B'),aware(target['start'])))
        window={**self.protocol['window'],'start':now.isoformat(),'end':(now+pd.Timedelta(days=30)).isoformat(),'tolerance_seconds':30*86400}
        record=self._pair(targets[0],state,window);record.update(primary=False,scope='diagnostic_smoke_not_evaluation')
        path=self.diagnostics.put('smoke:'+record['information_cutoff'],record)
        return dict(path=str(path),target=record['target']['source_key'],tier=record['target']['tier'],primary=False,
            p_control=record['control']['probabilities']['series']['a'],p_candidate=record['probabilities']['series']['a'],focus=record['focus'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--journal',type=Path,required=True)
    p.add_argument('--once',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--coverage',action='store_true')
    p.add_argument('--import-quotes',type=Path);p.add_argument('--template-id');p.add_argument('--template-output',type=Path)
    args=p.parse_args();collector=FocusCollector(args.study,args.journal)
    if args.coverage:print(json.dumps(collector.coverage()),flush=True);return
    if args.smoke:print(json.dumps(collector.smoke()),flush=True);return
    if args.import_quotes:print(json.dumps(collector.import_quotes(args.import_quotes)),flush=True);return
    if args.template_id:
        if not args.template_output:p.error('--template-output required')
        with args.template_output.open('x',encoding='utf-8',newline='') as out:out.write(collector.template(args.template_id))
        print(json.dumps(dict(template=str(args.template_output))),flush=True);return
    if args.once:print(json.dumps(collector.tick()),flush=True);return
    while aware(collector.clock())<aware(collector.protocol['window']['end']):
        if (collector.root/'STOP').exists():print('Stopped by independent Top60 STOP file',flush=True);return
        print(json.dumps(collector.tick()),flush=True);time.sleep(collector.protocol['loop_seconds'])


if __name__=='__main__':main()

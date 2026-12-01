"""Freeze independent team-Top60 coverage; never mutate earlier studies."""
from pathlib import Path
import pandas as pd

from scripts.run_baseline_research import ROOT, sha
from scripts.run_map_native_missing import read,write

OUT=ROOT/'reports/vrs_top60_prospective_20261118_v1/frozen'


def main():
    if OUT.exists():raise FileExistsError('Create a new version; frozen Top60 study already exists')
    old=ROOT/'reports/vrs_prospective_20261117_v1/frozen';original=read(old/'protocol.json')
    source=Path(original['baseline_study']);baseline=read(source/'protocol.json')
    manifest=read(original['candidate_manifest'])
    for path,digest in manifest['code_hashes'].items():assert sha(path)==digest
    for row in manifest['artifacts'].values():assert sha(row['path'])==row['sha256']
    for path,digest in read(old/'runtime_hashes.json').items():assert sha(path)==digest
    now=pd.Timestamp.now(tz='UTC').isoformat()
    if pd.Timestamp(now)>=pd.Timestamp(original['window']['start']):raise ValueError('Registration must precede future window')
    plan=read(OUT.parent/'protocol_plan.json');assert plan['window']==original['window']
    protocol={**plan,'frozen_at':now,'candidate_manifest':original['candidate_manifest'],
        'candidate_manifest_sha256':sha(original['candidate_manifest']),
        'baseline_study':str(source),'baseline_journal':original['baseline_journal'],
        'baseline_protocol_sha256':sha(source/'protocol.json'),'baseline_artifact_manifest_sha256':sha(source/'artifact_hashes.json'),
        'inputs_path':str(source/'inputs.json'),'inputs_sha256':sha(source/'inputs.json'),'inputs_available_at':baseline['frozen_at'],
        'vrs_journal':str(ROOT/'data/prospective_vrs/vrs_half_old_20261117_v1'),
        'vrs_source_study':str(old),'vrs_source_study_hashes':{name:sha(old/name) for name in ('protocol.json','runtime_hashes.json','identity_map.json','source_teams.json')},
        'require_capture_reference':True,'loop_seconds':30,'max_journal_bytes':250000000,'new_API_requests':0,'new_fits':0,'publishable':False}
    OUT.mkdir(parents=True)
    write(OUT/'protocol.json',protocol);write(OUT/'identity_map.json',read(old/'identity_map.json'));write(OUT/'source_teams.json',read(old/'source_teams.json'))
    runtime=[ROOT/'scripts'/name for name in ('vrs_top60_watch.py','vrs_top60_setup.py','vrs_prospective.py','vrs_prospective_watch.py','vrs_observations.py')]
    runtime.append(ROOT/'app/odds_import.py')
    write(OUT/'runtime_hashes.json',{str(path):sha(path) for path in runtime})
    print('Frozen Top60 study',OUT,flush=True)


if __name__=='__main__':main()

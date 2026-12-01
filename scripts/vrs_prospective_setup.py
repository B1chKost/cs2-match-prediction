"""Freeze a wrapper for existing candidate/control; never refit or mutate them."""
from pathlib import Path
import pandas as pd

from scripts.run_baseline_research import ROOT,sha
from scripts.run_map_native_missing import read,write
from scripts.confirmed_player_identity import confirmed_team_map

OUT=ROOT/'reports/vrs_prospective_20261117_v1/frozen'


def main():
    if OUT.exists():raise FileExistsError('Create a new version; do not overwrite frozen wrapper')
    candidate=ROOT/'reports/player_vrs_corrected_20261117_v1/future_candidate/manifest.json'
    manifest=read(candidate)
    for path,h in manifest['code_hashes'].items():assert sha(path)==h
    for row in manifest['artifacts'].values():assert sha(row['path'])==row['sha256']
    old=ROOT/'reports/dual_study_20261117_v1/frozen';old_protocol=read(old/'protocol.json');inputs=read(old/'inputs.json')
    now=pd.Timestamp.now(tz='UTC').isoformat()
    if pd.Timestamp(now)>=pd.Timestamp(old_protocol['window']['start']):raise ValueError('Registration must precede independent window')
    audit=read(manifest['identity_evidence']['path'])
    assert sha(manifest['identity_evidence']['path'])==manifest['identity_evidence']['sha256']
    canonical=confirmed_team_map({k:dict(canonical=v,conflict=False) for k,v in inputs['canonical_teams'].items()},audit)
    protocol={**read(OUT.parent/'protocol_plan.json'),
        'frozen_at':now,'candidate_manifest':str(candidate),'candidate_manifest_sha256':sha(candidate),
        'baseline_study':str(old),'baseline_journal':str(ROOT/'data/prospective_dual/dual_study_20261117_v1'),
        'baseline_protocol_sha256':sha(old/'protocol.json'),'baseline_artifact_manifest_sha256':sha(old/'artifact_hashes.json'),
        'window':old_protocol['window'],'loop_seconds':30,'max_journal_bytes':250000000,'network_enabled':True,'max_vrs_requests':64,
        'old_study_unchanged':True,'new_fits':0,'reference_level3_budget':2,'publishable':False}
    OUT.mkdir(parents=True)
    write(OUT/'protocol.json',protocol);write(OUT/'identity_map.json',canonical);write(OUT/'source_teams.json',inputs['teams'])
    files=[ROOT/'scripts'/n for n in ('vrs_prospective.py','vrs_prospective_watch.py','vrs_observations.py','vrs_prospective_setup.py')]
    files.append(ROOT/'app/odds_import.py')
    write(OUT/'runtime_hashes.json',{str(p):sha(p) for p in files})
    print('Frozen wrapper',OUT,'window',protocol['window'],flush=True)


if __name__=='__main__':main()

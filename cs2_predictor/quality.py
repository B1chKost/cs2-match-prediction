"""Pure data admission/audit gates; never repair data or mutate production.

The event gate is the mandatory entry contract for any future event dataset.
No event trainer is enabled by this module. Baseline admission is independent.
"""
import re
import pandas as pd


def aware(value):
    time=pd.Timestamp(value)
    if pd.isna(time) or time.tzinfo is None:
        raise ValueError('An explicit timezone is required')
    return time.tz_convert('UTC')


def audit_match_rows(rows):
    issues=[]
    seen=set()
    for i,row in enumerate(rows):
        def issue(code):
            issues.append(dict(row=i,id=row.get('id'),code=code))
        key=row.get('id')
        if not key or str(key) in seen:
            issue('duplicate_id' if key else 'missing_id')
        seen.add(str(key))
        a,b=row.get('team_a_id'),row.get('team_b_id')
        if not a or not b or str(a)==str(b):
            issue('team_ids')
        if not row.get('tournament_id'):
            issue('tournament_id')
        if row.get('tournament_tier') not in ('S','A','B'):
            issue('tier')
        if row.get('best_of') not in (1,3,5):
            issue('best_of')
        status=row.get('status')
        if status not in ('finished','not_started','running','canceled','postponed'):
            issue('status')
        winner=row.get('winner_id')
        if winner is not None and str(winner) not in (str(a),str(b)):
            issue('winner')
        if status=='finished' and (winner is None or not row.get('end')):
            issue('finished_incomplete')
        if status=='not_started' and (winner is not None or row.get('end')):
            issue('prematch_result')
        try:
            start=aware(row.get('start'))
            end=aware(row['end']) if row.get('end') else None
            if end is not None and end<start:
                issue('time_order')
        except (ValueError,TypeError,OverflowError):
            issue('timestamp')
    return issues


def audit_temporal_partition(train,validation,test,validation_start,test_start,cutoff):
    boundaries=list(map(aware,(validation_start,test_start,cutoff)))
    if not boundaries[0]<boundaries[1]<boundaries[2]:
        raise ValueError('Temporal boundaries must be strictly increasing')
    issues=[]
    ids=[set(v.id) for v in (train,validation,test)]
    if any(ids[i]&ids[j] for i in range(3) for j in range(i+1,3)):
        issues.append('overlapping_ids')
    for name,frame,lower,upper in (('train',train,None,boundaries[0]),
             ('validation',validation,boundaries[0],boundaries[1]),('test',test,boundaries[1],boundaries[2])):
        for row in frame.to_dict('records'):
            start,end=aware(row['start']),aware(row['end'])
            if end<start or end>=upper or (lower is not None and start<lower):
                issues.append(f'{name}_boundary')
    return sorted(set(issues))


def require_event_training_manifest(record,prediction_time):
    """Fail closed on technical/QC/identity/availability uncertainty.

    A reviewed quality manifest must provide independently verified expected
    metadata. ParserRun.status='success' alone never satisfies this contract.
    """
    errors=[]
    if record.get('technical_status')!='success':
        errors.append('technical_status')
    if record.get('qc_passed') is not True:
        errors.append('qc_passed')
    digest=record.get('file_sha256','')
    if not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest) or digest!=record.get('verified_sha256'):
        errors.append('integrity')
    rounds=record.get('parsed_rounds')
    if not isinstance(rounds,int) or rounds<=0 or rounds!=record.get('expected_rounds'):
        errors.append('round_completeness')
    score=record.get('score')
    if (not isinstance(score,list) or len(score)!=2 or any(type(v) is not int or v<0 for v in score)
            or sum(score)!=rounds or score!=record.get('expected_score') or score[0]==score[1]):
        errors.append('final_score')
    teams=record.get('team_ids',[])
    expected=record.get('expected_team_ids',[])
    if (not isinstance(teams,list) or len(teams)!=2 or not all(isinstance(v,str) and v for v in teams)
            or len(set(teams))!=2 or not isinstance(expected,list) or set(teams)!=set(expected)):
        errors.append('teams')
    if not record.get('map_name') or record.get('map_name')!=record.get('expected_map_name'):
        errors.append('map')
    ids=record.get('steamids',[])
    if (not isinstance(ids,list) or len(ids)!=10 or not all(isinstance(v,str) and re.fullmatch('[0-9]{17}',v) and 0<int(v)<2**64 for v in ids)
            or len(set(ids))!=10):
        errors.append('steamids')
    if record.get('matching_status')!='confirmed' or not record.get('matching_evidence','').strip():
        errors.append('pandascore_matching')
    try:
        target=aware(prediction_time)
        played,available=aware(record.get('played_at')),aware(record.get('available_at'))
        if played>=target or available>=target or available<played:
            errors.append('availability')
    except (ValueError,TypeError,OverflowError):
        errors.append('availability')
    if errors:
        raise ValueError('Event training admission refused: '+', '.join(errors))

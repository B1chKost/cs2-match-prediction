"""Read-only baseline adapter and independent immutable VRS forecast journal."""
import math
import pandas as pd

from cs2_predictor.prospective import validate_prediction
from cs2_predictor.quality import aware
from scripts.dual_study import prediction_due
from scripts.vrs_strength_models import vrs_features


class ForecastNotDue(ValueError):
    """A missed/early time window; distinct from corrupted inference inputs."""


def build_prediction(baseline, *, clock, model, snapshots, canonical_team, window, candidate_id, frozen_at, source_path, market=None):
    validate_prediction(baseline)
    at=aware(clock());cutoff=aware(baseline['as_of']);target=baseline['target']
    old_completed=aware(baseline['prediction_completed_at'])
    if not prediction_due(target,at,window) or not prediction_due(target,cutoff,window):
        raise ForecastNotDue('Outside the prospective forecast horizon/window; never backfill')
    if not old_completed<at or aware(frozen_at)>cutoff or aware(model.cutoff_)>=cutoff:
        raise ValueError('Reference/model not available before inference')
    if target['team_a']==target['team_b'] or target['best_of'] not in (1,3,5):
        raise ValueError('Invalid target teams/format')
    old=baseline['probabilities']['series'];prior=float(old['a'])
    features_target=dict(start=baseline['as_of'],team_a=canonical_team(target['team_a']),team_b=canonical_team(target['team_b']))
    observed=[s for s in snapshots if aware(s['captured_at'])<cutoff and aware(s['nominal_date'])<=cutoff]
    observed.sort(key=lambda s:(aware(s['nominal_date']),aware(s['captured_at'])),reverse=True)
    features=vrs_features(features_target,observed,historical=False)
    frame=pd.DataFrame([{**features,'best_of':target['best_of']}])
    vrs=float(model.predict(frame,[prior])[0]);p=(vrs+prior)/2
    completed=aware(clock())
    payload=dict(as_of=at.isoformat(),prediction_completed_at=completed.isoformat(),information_cutoff=baseline['as_of'],
        target=dict(target),source=dict(available_at=old_completed.isoformat(),path=str(source_path)),
        probabilities={'series':dict(a=p,b=1-p,model_version=candidate_id,created_at=frozen_at)},
        baseline_reference=dict(path=str(source_path),as_of=baseline['as_of'],completed_at=baseline['prediction_completed_at'],
                                study_id=baseline.get('study_id'),p=prior),
        vrs=dict(p=vrs,strict_captured_asof=True,features={k:(None if pd.isna(v) else v) for k,v in features.items()},
                 snapshot_captures=[s['captured_at'] for s in observed]),
        market=market or dict(status='missing_observed_quote',p=None))
    validate_prediction(payload)
    return payload


def select_quote(rows, target, cutoff, max_age_seconds=900):
    at=aware(cutoff);eligible=[]
    for row in rows:
        if row.get('match_id')!=target['source_key'] or row.get('best_of')!=target['best_of'] or row.get('market')!='series_winner':
            continue
        if {row.get('team_a'),row.get('team_b')}!={target['team_a'],target['team_b']}:
            continue
        seen,received=aware(row['captured_at']),aware(row['received_at'])
        if not seen<=received<at or not 0<=(at-seen).total_seconds()<=max_age_seconds:
            continue
        a,b=float(row['odds_a']),float(row['odds_b'])
        if not all(math.isfinite(p) and p>1 for p in (a,b)) or not row.get('bookmaker','').strip():
            raise ValueError('Invalid bookmaker decimal quote')
        if row['team_a']!=target['team_a']:a,b=b,a
        total=1/a+1/b
        eligible.append(dict(status='observed_pre_cutoff',p=(1/a)/total,odds_a=a,odds_b=b,bookmaker=row['bookmaker'],
            captured_at=row['captured_at'],received_at=row['received_at'],overround=total-1,
            probability_method='proportional_inverse_price',quote_key=row.get('quote_key')))
    eligible.sort(key=lambda r:aware(r['captured_at']),reverse=True)
    if len(eligible)>1 and aware(eligible[0]['captured_at'])==aware(eligible[1]['captured_at']):
        raise ValueError('Ambiguous same-time market quotes')
    return eligible[0] if eligible else None


def settlement(prediction, result, observed_at, window):
    target=prediction['target'];reasons=[]
    if result.get('source_key')!=target['source_key']:reasons.append('result_identity_changed')
    if {result.get('team_a'),result.get('team_b')}!={target['team_a'],target['team_b']}:reasons.append('team_pair_changed')
    if result.get('best_of')!=target['best_of']:reasons.append('format_changed')
    valid=result.get('status')=='finished' and result.get('winner') in (target['team_a'],target['team_b']) and result.get('start') and result.get('end')
    if not valid:reasons.append('unresolved_or_invalid_result')
    else:
        start,end=aware(result['start']),aware(result['end'])
        if not start<end<=aware(observed_at):reasons.append('invalid_completion_time')
        if aware(prediction['prediction_completed_at'])>=start:reasons.append('forecast_not_before_actual_start')
        actual={**target,'start':result['start']}
        if not prediction_due(actual,prediction['information_cutoff'],window):reasons.append('actual_horizon_changed')
    return dict(observed_at=observed_at,result=dict(result),y=int(result['winner']==target['team_a']) if valid else None,
        eligible_primary=not reasons,exclusion_reasons=sorted(set(reasons)),market_p=prediction['market'].get('p'))

"""Admission from played maps, never infer that a null result type is a loss."""
from collections import Counter
from cs2_predictor.map_qc import terminal


def confirm_played_series(match,maps):
    def reject(reason):return dict(passed=False,reason=reason)
    if match.get('status')!='completed' or match.get('result_type') not in (None,'played'):
        return reject('not_completed_or_explicit_nonplayed')
    if match.get('format') not in ('bo1','bo3','bo5'):return reject('unsupported_format')
    a,b=match.get('score_a'),match.get('score_b');bo=int(match['format'][2:])
    if type(a) is not int or type(b) is not int or min(a,b)<0 or max(a,b)!=(bo+1)//2 or a==b:
        return reject('invalid_series_score')
    expected=match['team_a_id'] if a>b else match['team_b_id']
    if match.get('winner_team_id')!=expected:return reject('winner_conflict')
    if len({r['id'] for r in maps})!=len(maps) or any(r.get('match_id')!=match['id'] for r in maps):
        return reject('map_identity_conflict')
    played=[]
    for r in maps:
        if r.get('status')!='played':
            if r.get('status') in ('unplayed','not_played','scheduled','not_started') and r.get('score_a') is None and r.get('score_b') is None:continue
            return reject('nonplayed_map_with_result')
        x,y=r.get('score_a'),r.get('score_b')
        if type(x) is not int or type(y) is not int or min(x,y)<0 or not terminal(sorted((x,y))):return reject('invalid_map_score')
        played.append(r)
    if len(played)!=a+b or sorted(r.get('map_number') for r in played)!=list(range(1,a+b+1)):
        return reject('incomplete_map_sequence')
    wins=Counter('a' if r['score_a']>r['score_b'] else 'b' for r in played)
    if [wins['a'],wins['b']]!=[a,b]:return reject('maps_disagree_with_series')
    return dict(passed=True,evidence='played_maps_reconcile_series',map_ids=[r['id'] for r in played])

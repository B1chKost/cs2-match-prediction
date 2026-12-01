from copy import deepcopy

import pytest

from scripts.hltv_match_observations import normalize_match_observation, observed_context

AT='2026-11-18T10:04:21Z'


def fixture():
    return dict(schema='hltv-match-source-observation-v1',source_match_id='hltv:match:2400629',
        source_url='https://www.hltv.org/matches/2400629/walczaki-vs-kuusamo-cct-2026-europe-series-15-closed-qualifier',
        observed_at=AT,match_status='upcoming',start_at=None,end_at=None,best_of=3,
        historical_availability_verified=False,admitted_for_training=False,
        veto=dict(kind='simulated',source_labels=['Maps Simulated','Veto simulation'],
            steps=[dict(order=1,actor='Walczaki',action='pick',map_name='Ancient',probability_percent=62)]),
        lineups=[dict(team_name='Walczaki',kind='listed',source_scope_verified=True,
            players=[dict(nick=nick,player_id=None,substitute=nick in ('eskyy','mrouz')) for nick in ('reiko','eskyy','bajmi','olimp','mrouz')])],
        player_stats=None,highlighted_profiles=[dict(nick='reiko',team_name='Walczaki',scope='past_3_months_as_displayed',
            rating=1.21,rating_label='Rating',rating_version=None,swing_percentage_points=1.62,swing_display='+1.62%'),
            dict(nick='Keksimage',team_name='KUUSAMO',scope='past_3_months_as_displayed',
            rating=1.17,rating_label='Rating',rating_version=None,swing_percentage_points=.84,swing_display='+0.84%')])


@pytest.mark.fast
def test_simulated_veto_and_listed_substitutes_never_become_actual_or_played_fives():
    raw=fixture();n=normalize_match_observation(raw)
    assert n['veto']['actual_steps']==[] and len(n['veto']['simulation_steps'])==1
    assert 'steps' not in n['veto'] and n['played_fives']==[]
    assert n['lineups'][0]['confirmed_played_five'] is False
    assert len(n['highlighted_profiles'])==2 and n['highlighted_profiles'][0]['rating_version'] is None
    assert raw['veto']['steps'][0]['probability_percent']==62


@pytest.mark.fast
def test_cannot_relabel_simulated_percentages_as_actual_veto():
    raw=fixture();raw['veto']['kind']='actual_as_displayed'
    with pytest.raises(ValueError,match='simulat'):normalize_match_observation(raw)
    raw['veto']['source_labels']=['Maps']
    with pytest.raises(ValueError,match='probab'):normalize_match_observation(raw)


@pytest.mark.fast
def test_partial_stats_remain_partial_and_nonfinite_values_fail():
    raw=fixture();raw['match_status']='finished';raw['veto']=dict(kind='actual_as_displayed',source_labels=['Maps'],steps=[])
    raw['player_stats']=dict(scope='first_displayed_all_maps_table',source_scope_verified=False,rating_label='Rating 3.0',expected_rows=10,
        rows=[dict(nick='xfl0ud',team_id='hltv:team:13286',player_id=None,rating=1.22,swing_percentage_points=.60,adr=82.1,kast_percent=75.6)])
    n=normalize_match_observation(raw)
    assert len(n['player_stats']['rows'])==1 and n['player_stats']['missing_player_rows']==9
    assert n['player_stats']['eligible_for_model_history'] is False
    assert n['historical_prematch_available'] is False and n['admitted_for_training'] is False
    raw['player_stats']['rows'][0]['swing_percentage_points']=float('inf')
    with pytest.raises(ValueError):normalize_match_observation(raw)


@pytest.mark.fast
def test_capture_boundary_is_strict_and_cannot_backfill_old_prediction():
    raw=fixture()
    for cutoff in ('2026-06-15T00:00:00Z',AT):
        c=observed_context([raw],cutoff,raw['source_match_id'])
        assert c['target'] is None and c['history']==[]
    c=observed_context([raw],'2026-11-18T10:04:22Z',raw['source_match_id'])
    assert c['target']['source_match_id']==raw['source_match_id'] and c['target']['veto']['actual_steps']==[]


@pytest.mark.fast
def test_past_veto_and_boxscore_are_not_own_target_prematch_features():
    raw=fixture();raw['match_status']='finished';raw['start_at']='2026-11-12T07:55:00Z';raw['end_at']='2026-11-12T12:00:00Z'
    raw['veto']=dict(kind='actual_as_displayed',source_labels=['Maps','Match over'],steps=[dict(order=1,actor='FUT',action='remove',map_name='Inferno')])
    c=observed_context([raw],'2026-11-18T10:05:00Z',raw['source_match_id'])
    assert c['target'] is None and c['target_status']=='already_started_or_resolved' and c['history']==[]
    other=observed_context([raw],'2026-11-18T10:05:00Z','hltv:match:999')
    assert len(other['history'])==1 and len(other['history'][0]['veto']['actual_steps'])==1
    assert other['history'][0]['historical_prematch_available'] is False


@pytest.mark.fast
def test_latest_observed_revision_and_tie_ambiguity():
    raw=fixture();new=deepcopy(raw);new['observed_at']='2026-11-18T10:06:00Z'
    new['highlighted_profiles'][0]['swing_percentage_points']=1.5
    new['highlighted_profiles'][0]['swing_display']='+1.50%'
    c=observed_context([new,raw],'2026-11-18T10:05:00Z',raw['source_match_id'])
    assert c['target']['highlighted_profiles'][0]['swing_percentage_points']==1.62
    bad=deepcopy(raw);bad['highlighted_profiles'][0]['swing_percentage_points']=1.5
    bad['highlighted_profiles'][0]['swing_display']='+1.50%'
    with pytest.raises(ValueError,match='Ambiguous'):observed_context([raw,bad],'2026-11-18T10:07:00Z',raw['source_match_id'])


@pytest.mark.fast
@pytest.mark.parametrize('change',[{'source_match_id':'hltv:match:1'},{'observed_at':'2026-11-18T10:04:21'},
    {'match_status':'invented'},{'admitted_for_training':True}])
def test_wrong_identity_time_or_automatic_training_admission_rejected(change):
    with pytest.raises(ValueError):normalize_match_observation({**fixture(),**change})


@pytest.mark.fast
def test_confirmed_played_five_needs_finished_verified_boxscore_and_stable_ids():
    raw=fixture();raw['match_status']='finished';lineup=raw['lineups'][0]
    lineup['kind']='played_boxscore'
    for i,player in enumerate(lineup['players']):player['player_id']='hltv:player:'+str(i+1)
    admitted=normalize_match_observation(raw)
    assert len(admitted['played_fives'])==1
    for status in ('upcoming','live'):
        assert normalize_match_observation({**raw,'match_status':status})['played_fives']==[]
    lineup['source_scope_verified']=False
    assert normalize_match_observation(raw)['played_fives']==[]
    lineup['source_scope_verified']=True;lineup['players'][0]['player_id']='guessed-nick-id'
    with pytest.raises(ValueError,match='player ID'):normalize_match_observation(raw)


@pytest.mark.fast
def test_percent_swing_is_not_silently_converted_to_probability_or_filled_for_team():
    raw=fixture();raw['highlighted_profiles'][0]['swing_percentage_points']=.0162
    with pytest.raises(ValueError,match='unit mismatch'):normalize_match_observation(raw)
    raw=fixture();normalized=normalize_match_observation(raw)
    assert normalized['highlighted_profiles'][0]['swing_percentage_points']==1.62
    assert {p['nick'] for p in normalized['highlighted_profiles']}=={'reiko','Keksimage'}

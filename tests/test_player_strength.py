from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from scripts.player_strength_data import SCHEMA, PlayerHistory, parse_vrs, player_observation


def fixture():
    label = dict(id='map1', series_id='rlin:1', source_kind='rlin_map', qc_passed=True,
                 team_a='hltv:team:1', team_b='hltv:team:2', start='2026-05-01T00:00Z',
                 ended_at='2026-05-01T02:00Z', available_at='2026-05-01T02:00Z',
                 observed_available_at='2026-11-17T00:00Z', map_name='de_mirage',
                 round_score={'hltv:team:1': 13, 'hltv:team:2': 7})
    players, bindings, teams = [], [], []
    for team in (1, 2):
        for j in range(5):
            key = str(team * 10 + j)
            bindings.append(dict(steamid=key, hltvPlayerId=key, name='p'+key,
                                 teamHltvTeamId=str(team), teamName='Team'+str(team)))
            players.append(dict(steamid=key, name='p'+key, rounds_played=20,
                                team_name='Team'+str(team), team_num=0,
                                kills=10, deaths=10, assists=2, damage_total=1500,
                                headshot_kills=4,
                                approx_metrics=dict(rltv_rating_2_1=1., impact_rating=1.,
                                    kast_pct=70., opener_kills=2, opener_deaths=2,
                                    trades=2, traded_deaths=2,
                                    raw_round_wpa_total=20. if team==1 else -20.,
                                    round_swing=1. if team==1 else -1.)))
        teams.append(dict(teamName='Team'+str(team), kills=50, deaths=50, adr=75., rltv=1.))
    source = dict(id='map1', teamStats=teams, downloaded_at='2026-11-17T00:00Z',
                  event_qc_passed=False, metadata=dict(players=players, metadata=dict(playerTeams=bindings)))
    return label, source


def admitted():
    label, source = fixture()
    result = player_observation(label, source)
    assert result['passed'], result
    return result['observation']


def target(**kw):
    return dict(series_id='current', team_a='hltv:team:1', team_b='hltv:team:3',
                start='2026-06-01T00:00Z', **kw)


@pytest.mark.fast
def test_player_qc_is_separate_from_event_qc_and_preserves_metric_identity():
    label, source = fixture()
    result = player_observation(label, source)
    assert result['passed'] and result['swing_passed']
    obs = result['observation']
    assert obs['metric_source']=='rlin-approx-v1' and obs['event_training_allowed'] is False
    assert len(obs['players'])==10
    assert {p['team'] for p in obs['players']}==set(label['round_score'])
    assert {p['rating_approx'] for p in obs['players']}=={1.}
    assert obs['captured_at']=='2026-11-17T00:00Z'
    assert not any('rating_3' in p for p in obs['players'])


@pytest.mark.fast
@pytest.mark.parametrize('damage', ['duplicate', 'rounds', 'unbound', 'ambiguous', 'not_five',
                                   'nan', 'kast', 'opening', 'team_total', 'unadmitted'])
def test_rejects_incomplete_or_inconsistent_player_maps(damage):
    label, source = fixture()
    ps=source['metadata']['players'];bs=source['metadata']['metadata']['playerTeams']
    if damage=='duplicate':ps[1]['steamid']=ps[0]['steamid']
    elif damage=='rounds':ps[0]['rounds_played']=19
    elif damage=='unbound':bs.pop()
    elif damage=='ambiguous':bs.append({**bs[0], 'teamHltvTeamId':'2'})
    elif damage=='not_five':bs[0]['teamHltvTeamId']='2'
    elif damage=='nan':ps[0]['approx_metrics']['rltv_rating_2_1']=np.inf
    elif damage=='kast':ps[0]['approx_metrics']['kast_pct']=101
    elif damage=='opening':ps[0]['approx_metrics']['opener_kills']=8
    elif damage=='team_total':source['teamStats'][0]['kills']=51
    elif damage=='unadmitted':label['qc_passed']=False
    result=player_observation(label,source)
    assert result['passed'] is False and result['reason']


@pytest.mark.fast
@pytest.mark.parametrize('bad', ['unit', 'zero_sum', 'infinite'])
def test_bad_swing_is_missing_without_discarding_consistent_boxscore(bad):
    label,source=fixture();m=source['metadata']['players'][0]['approx_metrics']
    if bad=='unit':m['round_swing']=12.
    elif bad=='zero_sum':m['raw_round_wpa_total']=40.;m['round_swing']=2.
    else:m['round_swing']=np.inf
    result=player_observation(label,source)
    assert result['passed'] and result['swing_passed'] is False
    assert all(p['swing_approx'] is None for p in result['observation']['players'])


@pytest.mark.fast
def test_profiles_require_strict_availability_and_exclude_own_pair_and_parent():
    obs=admitted();probe=target();history=PlayerHistory([obs],historical=True)
    values=history.features(probe)
    assert values['player_covered_a']==5 and values['player_covered_b']==0
    assert values['player_rating_mean_a']==pytest.approx(1.)
    assert np.isnan(values['player_rating_mean_b'])
    assert PlayerHistory([obs]).features(probe)['player_covered_a']==0
    late={**obs,'available_at':probe['start']}
    own={**obs,'series_id':'current'}
    clock={**obs,'series_id':'different','start':'2026-05-31T23:00Z',
           'ended_at':'2026-05-31T23:20Z','available_at':'2026-05-31T23:20Z',
           'team_b':probe['team_b']}
    for row in (late,own,clock):
        assert PlayerHistory([row],historical=True).features(probe)['player_covered_a']==0
    future=deepcopy(obs);future['available_at']='2026-07-01T00:00Z'
    future['players'][0]['rating_approx']=4.
    got=PlayerHistory([obs,future],historical=True).features(probe)
    for key in values:np.testing.assert_equal(got[key],values[key])
    reverse=history.features({**probe,'team_a':probe['team_b'],'team_b':probe['team_a']})
    for key in values:
        if key.endswith('_a'):np.testing.assert_equal(values[key],reverse[key[:-1]+'b'])


VRS = '''### Standings as of 2026_05_04<br />
| Standing | Points | Team Name | Roster | |
| :- | -: | :- | :- | :- |
| 1 | 2000 | Team1 | p10, p11, p12, p13, p20 | [details](x) |
| 80 | 400 | Team3 | unknown1, unknown2, unknown3, unknown4, unknown5 | [details](y) |
'''


@pytest.mark.fast
def test_ranked_rosters_have_explicit_retrospective_mode_and_transfer_player_history():
    aliases={'team1':{'hltv:team:1'},'team3':{'hltv:team:3'}}
    snapshot=parse_vrs(VRS,'2026-05-04','2026-11-17T00:00Z',aliases)
    h=PlayerHistory([admitted()],[snapshot],historical=True)
    f=h.features(target())
    assert f['player_lineup_source_a']==2 and f['player_covered_a']==5
    assert f['player_transfers_a']==1 and f['player_retained_a']==pytest.approx(.8)
    assert h.focus(target())=={'rank_a':1,'rank_b':80,'slice':'cross_target'}
    assert PlayerHistory([admitted()],[snapshot]).focus(target())['slice']=='unknown'
    assert h.focus({**target(),'start':'2026-05-06T00:00Z'})['slice']=='unknown'
    assert h.focus({**target(),'start':'2026-05-06T00:00:01Z'})['slice']=='cross_target'
    # Nickname conflicts never make a transfer or assign the wrong Steam ID.
    other=deepcopy(admitted());other['id']='other';other['series_id']='other'
    other['players'][5]['name']='p10';other['players'][5]['steamid']='999'
    assert PlayerHistory([admitted(),other],[snapshot],historical=True).features(target())['player_covered_a']==4


@pytest.mark.fast
def test_vrs_rejects_date_mismatch_and_ambiguous_team_aliases():
    with pytest.raises(ValueError):parse_vrs(VRS,'2026-05-05','2026-11-17T00:00Z',{})
    result=parse_vrs(VRS,'2026-05-04','2026-11-17T00:00Z',{'team1':{'a','b'}})
    assert not result['teams']


@pytest.mark.fast
@pytest.mark.parametrize('member_count', [2, 3, 4, 6])
def test_vrs_partial_ranked_core_keeps_rank_without_inventing_full_lineup(member_count):
    # Real official snapshot shape: ODDIK had only four ranked core members.
    members = ['p10', 'p11', 'p12', 'p13', 'p20', 'p21'][:member_count]
    partial = VRS.replace('p10, p11, p12, p13, p20', ', '.join(members))
    snapshot = parse_vrs(partial, '2026-05-04', '2026-11-17T00:00Z', {'team1':{'hltv:team:1'}})
    row = snapshot['teams']['hltv:team:1']
    assert row['rank'] == 1 and row['roster'] == [] and row['roster_complete'] is False
    assert len(row['ranked_core']) == member_count
    h = PlayerHistory([admitted()], [snapshot], historical=True)
    f = h.features(target())
    assert f['player_lineup_source_a'] == 1 and f['player_identity_known_a'] == 5
    empty = PlayerHistory([], [snapshot], historical=True).features(target())
    assert empty['player_lineup_source_a'] == 0 and empty['player_identity_known_a'] == 0

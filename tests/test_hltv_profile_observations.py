from copy import deepcopy
import json

import pytest

from scripts.hltv_profile_observations import parse_profile, roster_context


TEXT='''## m0NESY statistics(Past 3 months • 59 maps)

Rating 3.0

1.27

Firepower
80/100
Entrying
53/100
Trading
47/100
Opening
55/100
Closing
73/100
Sniping
93/100
Utility
64/100
'''
URL='https://www.hltv.org/player/19230/m0nesy'
AT='2026-11-18T10:00:00Z'


def profile(**changes):
    row=parse_profile(TEXT,URL,AT,expected_nick='m0NESY')
    return {**row,**changes}


def roster():
    return dict(schema='hltv-starter-roster-v1',team_id='hltv:team:11283',
        source_url='https://www.hltv.org/team/11283/falcons',observed_at=AT,
        player_ids=['hltv:player:19230','hltv:player:429','hltv:player:3741','hltv:player:12018','hltv:player:21819'],
        confirmed_match_lineup=False)


@pytest.mark.fast
def test_profile_keeps_rating_window_and_skill_units_without_inventing_role_or_swing():
    row=profile()
    assert row['player_id']=='hltv:player:19230' and row['maps']==59 and row['rating_3_0']==1.27
    assert row['scope']=='past_3_months_as_displayed' and row['window_start'] is None
    assert row['skills']['sniping']==93 and row['skills']['utility']==64
    assert row['role'] is None and row['swing'] is None
    assert json.loads(json.dumps(row,allow_nan=False))==row
    assert parse_profile(TEXT,URL,'2026-11-18T13:00:00+03:00',expected_nick='m0NESY')['observed_at']==row['observed_at']


@pytest.mark.fast
@pytest.mark.parametrize('text,url,at,nick',[
    (TEXT.replace('1.27','inf'),URL,AT,'m0NESY'),
    (TEXT.replace('1.27','-1.0'),URL,AT,'m0NESY'),
    (TEXT.replace('93/100','101/100'),URL,AT,'m0NESY'),
    (TEXT.replace('Past 3 months','Past 1 month'),URL,AT,'m0NESY'),
    (TEXT,'https://other.test/player/19230/m0nesy',AT,'m0NESY'),
    (TEXT,URL,'2026-11-18T10:00:00','m0NESY'),
    (TEXT,URL,AT,'different'),
    (TEXT+'\nRating 3.0\n1.0\n',URL,AT,'m0NESY'),
])
def test_profile_rejects_wrong_scope_identity_nonfinite_or_out_of_range(text,url,at,nick):
    with pytest.raises(ValueError):parse_profile(text,url,at,expected_nick=nick)


@pytest.mark.fast
def test_missing_metric_keeps_other_observed_groups():
    row=parse_profile(TEXT.replace('93/100','—'),URL,AT,expected_nick='m0NESY')
    assert row['skills']['sniping'] is None and row['rating_3_0']==1.27 and row['skills']['entrying']==53


@pytest.mark.fast
def test_context_requires_roster_and_profile_to_be_observed_strictly_before_cutoff():
    r=roster();p=profile()
    before=roster_context([p],r,AT)
    assert before['status']=='not_yet_observed' and before['members']==[]
    r['observed_at']='2026-11-18T09:59:00Z'
    same=roster_context([p],r,AT)
    assert same['covered_players']==0 and same['members'][0]['profile'] is None
    later=roster_context([p],r,'2026-11-18T10:01:00Z')
    assert later['covered_players']==1 and len(later['members'])==5
    assert later['members'][0]['profile']['rating_3_0']==1.27 and later['confirmed_match_lineup'] is False


@pytest.mark.fast
def test_context_selects_latest_prior_revision_and_never_future_records():
    r=roster();old=profile();new=profile(observed_at='2026-11-18T10:10:00+00:00',rating_3_0=1.30)
    cutoff='2026-11-18T10:05:00Z'
    expected=roster_context([old],r,cutoff)
    assert roster_context([new,old],r,cutoff)==expected
    selected=roster_context([old,new],r,'2026-11-18T10:11:00Z')
    assert selected['members'][0]['profile']['rating_3_0']==1.30
    assert old['rating_3_0']==1.27
    bad=deepcopy(r);bad['player_ids'][1]=bad['player_ids'][0]
    with pytest.raises(ValueError):roster_context([old],bad,cutoff)
    with pytest.raises(ValueError):roster_context([old,profile(rating_3_0=1.9)],r,cutoff)


@pytest.mark.fast
@pytest.mark.parametrize('changes',[
    {'scope':'current_team_period'},
    {'source_url':'https://www.hltv.org/player/429/karrigan'},
    {'rating_3_0':float('inf')},
    {'maps':-1},
    {'role':'AWP'},
    {'swing':3.7},
])
def test_context_rejects_incompatible_or_corrupt_structured_observations(changes):
    with pytest.raises(ValueError):
        roster_context([profile(**changes)],roster(),'2026-11-18T10:01:00Z')


@pytest.mark.fast
def test_context_validates_skill_units_but_keeps_legitimate_missing_groups():
    row=profile();row['skills']['sniping']=None
    good=roster_context([row],roster(),'2026-11-18T10:01:00Z')
    assert good['members'][0]['profile']['skills']['sniping'] is None
    bad=deepcopy(row);bad['skills']['utility']=101
    with pytest.raises(ValueError):roster_context([bad],roster(),'2026-11-18T10:01:00Z')
    # A later incompatible record must not invalidate an earlier valid snapshot.
    bad['observed_at']='2026-11-18T11:00:00Z'
    assert roster_context([bad,row],roster(),'2026-11-18T10:01:00Z')==good

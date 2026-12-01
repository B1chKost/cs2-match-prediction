from copy import deepcopy
import pytest

from scripts.confirmed_player_identity import confirmed_team_map


@pytest.mark.fast
def test_reviewed_id_mapping_is_applied_without_fuzzy_names_or_input_mutation():
    original={'pandascore:1':{'canonical':'hltv:team:2','conflict':False}}
    before=deepcopy(original)
    audit={'pandascore:130564':dict(accepted=True,canonical='hltv:team:11283',evidence=[{'a':1},{'a':2}])}
    result=confirmed_team_map(original,audit)
    assert result['pandascore:130564']=='hltv:team:11283'
    assert result['pandascore:1']=='hltv:team:2' and original==before
    assert 'Team Falcons' not in result
    assert 'pandascore:130564' not in confirmed_team_map(original,{'pandascore:130564':{**audit['pandascore:130564'],'accepted':False}})


@pytest.mark.fast
@pytest.mark.parametrize('bad',['conflict','wrong_id','insufficient','unknown_key'])
def test_conflicting_or_unproved_repairs_fail_closed(bad):
    mappings={};key='pandascore:130564'
    row=dict(accepted=True,canonical='hltv:team:11283',evidence=[{},{}])
    if bad=='conflict':mappings[key]={'canonical':'hltv:team:999','conflict':False}
    elif bad=='wrong_id':row['canonical']='hltv:team:999'
    elif bad=='insufficient':row['evidence']=[{}]
    else:key='pandascore:777'
    with pytest.raises(ValueError):confirmed_team_map(mappings,{key:row})

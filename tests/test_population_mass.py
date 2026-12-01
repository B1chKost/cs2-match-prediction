import pandas as pd
import pytest

from scripts.population_mass import low_tier_weight

pytestmark=pytest.mark.fast


def test_lower_tier_growth_does_not_change_target_group_mass_or_read_labels():
    target=pd.DataFrame(dict(tier=['S','A','B'],y=[1,0,1]))
    low=pd.DataFrame(dict(tier=['C','D'],y=[0,1]))
    for copies in (1,10):
        frame=pd.concat([target,*[low]*copies],ignore_index=True)
        weight=low_tier_weight(frame)
        assert len(target)/(len(target)+len(low)*copies*weight)==pytest.approx(.8)
        assert weight==low_tier_weight(frame.assign(y=1-frame.y))


def test_missing_population_never_invents_rows_or_allows_unknown_tiers():
    assert low_tier_weight(pd.DataFrame(dict(tier=['S','B'])))==0
    with pytest.raises(ValueError):low_tier_weight(pd.DataFrame(dict(tier=['C','D'])))
    with pytest.raises(ValueError):low_tier_weight(pd.DataFrame(dict(tier=['S',None])))

"""Fixed training-population mass; no outcome-dependent weighting."""


def low_tier_weight(frame):
    if not frame.tier.isin(['S','A','B','C','D']).all():
        raise ValueError('Known tier required for population weights')
    target=int(frame.tier.isin(['S','A','B']).sum())
    lower=len(frame)-target
    if target==0:raise ValueError('No target-population labels')
    return .25*target/lower if lower else 0.

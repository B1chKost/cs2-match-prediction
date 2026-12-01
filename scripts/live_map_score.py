"""MR12 map winner after a completed round; repeated MR3 overtime."""
from functools import lru_cache
from math import comb, exp, isfinite, log, log1p

SCHEMA = 'live-map-mr12-mr3-score-v1'


def score_state(a, b):
    """Return (block half-length, local A, local B, terminal winner or None)."""
    if any(type(n) is not int or n < 0 for n in (a, b)):
        raise ValueError('Счёт должен состоять из целых неотрицательных чисел.')
    half = 12
    if min(a, b) >= 12:
        base = 12 + 3 * ((min(a, b) - 12) // 3)
        a, b, half = a - base, b - base, 3
    if max(a, b) > half + 1:
        raise ValueError('Такой счёт недостижим при MR12 с овертаймами MR3.')
    winner = int(a > b) if max(a, b) == half + 1 else None
    return half, a, b, winner


def _block(a, b, half, q):
    remaining = 2 * half - a - b
    masses = [comb(remaining, k) * q**k * (1-q)**(remaining-k)
              for k in range(remaining + 1)]
    return sum(masses[half-a+1:]), masses[half-a]


@lru_cache(maxsize=8192)
def _fixed_round_probability(a, b, half, q):
    win, tie = _block(0, 0, 3, q)
    overtime = win / (1 - tie)
    win, tie = _block(a, b, half, q)
    return win + tie * overtime


def map_probability(a, b, prior, strength):
    """Equal latent round-skill mixture, tilted by pre-map winner odds."""
    if not isfinite(prior) or not 0 < prior < 1 or not isfinite(strength) or not .5 <= strength < 1:
        raise ValueError('Invalid pre-map probability or fitted round strength')
    half, x, y, winner = score_state(a, b)
    if winner is not None:
        return float(winner)
    log_odds = (a-b) * (log(strength) - log1p(-strength))
    weight = 1 / (1 + exp(-log_odds))
    neutral = (weight * _fixed_round_probability(x, y, half, strength)
               + (1-weight) * _fixed_round_probability(x, y, half, 1-strength))
    return prior * neutral / (prior * neutral + (1-prior) * (1-neutral))

"""Unfitted two-round scenario based on loadout and cash at freeze end."""
from dataclasses import dataclass
import json
from math import tanh

from scripts.live_map_score import map_probability, score_state

SCHEMA = 'live-map-economy-v1'
WEAPON_POWER = {
    weapon: power
    for power, weapons in enumerate((
        ('Без оружия', 'Glock-18', 'USP-S', 'P2000'),
        ('P250', 'Tec-9', 'Five-SeveN', 'CZ75-Auto', 'Dual Berettas', 'Desert Eagle', 'R8 Revolver', 'Zeus x27'),
        ('MAC-10', 'MP9', 'MP7', 'MP5-SD', 'UMP-45', 'PP-Bizon', 'P90',
         'Nova', 'XM1014', 'MAG-7', 'Sawed-Off', 'M249', 'Negev', 'SSG 08'),
        ('Galil AR', 'FAMAS'),
        ('AK-47', 'M4A1-S', 'M4A4', 'AUG', 'SG 553', 'SCAR-20', 'G3SG1'),
        ('AWP',),
    ))
    for weapon in weapons
}
MAX_CASH = 100_000


@dataclass(frozen=True)
class TeamEconomy:
    weapons: tuple[str, ...]
    cash: tuple[int, ...]
    loss_bonus: int | None = None

    def __post_init__(self):
        if len(self.weapons) != 5 or any(not isinstance(w, str) or w not in WEAPON_POWER for w in self.weapons):
            raise ValueError('Укажите известное оружие для каждого из пяти игроков.')
        amounts = self.cash if self.loss_bonus is None else (*self.cash, self.loss_bonus)
        if len(self.cash) != 5 or any(type(v) is not int or not 0 <= v <= MAX_CASH for v in amounts):
            raise ValueError('Деньги каждого игрока и loss bonus должны быть целыми суммами от 0 до 100 000.')

    @property
    def firepower(self):
        return sum(WEAPON_POWER[w] for w in self.weapons)

    @property
    def reserve_if_lost(self):
        return None if self.loss_bonus is None else sum(self.cash) + 5 * self.loss_bonus


def parse_economy(content, names, score):
    """Read one snapshot bound to the displayed team order and completed score."""
    if len(content) > 16_384:
        raise ValueError('Размер снимка экономики ограничен 16 КБ.')
    try:
        snapshot = json.loads(content)
        uploaded_score = snapshot['score']
        if (snapshot['schema'] != SCHEMA or len(uploaded_score) != 2
                or any(type(v) is not int for v in uploaded_score)):
            raise ValueError('Несовместимый формат снимка.')
        teams = snapshot['teams']
        if tuple(uploaded_score) != score or [t['name'] for t in teams] != list(names):
            raise ValueError('В снимке должны совпадать счёт, команды и их порядок.')
        return tuple(TeamEconomy(tuple(p['weapon'] for p in t['players']),
                                 tuple(p['cash'] for p in t['players']), t.get('loss_bonus'))
                     for t in teams)
    except (TypeError, KeyError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('Некорректный JSON. Используйте шаблон снимка.') from exc


def economy_probability(a, b, prior, left: TeamEconomy, right: TeamEconomy):
    """Apply known loadouts to round one and hypothetical loss reserves to round two."""
    baseline = map_probability(a, b, prior, .5)
    if score_state(a, b)[3] is not None:
        return baseline

    current = .5 + .30 * tanh((left.firepower - right.firepower) / 10)
    difference = sum(left.cash) - sum(right.cash)
    if left.loss_bonus is not None and right.loss_bonus is not None:
        difference += 5 * (left.loss_bonus - right.loss_bonus)
    reserve = .5 + .10 * tanh(difference / 10_000)

    completed = a + b + 1
    if completed == 12 or (completed >= 24 and (completed - 24) % 3 == 0):
        reserve = .5

    def after_round(x, y):
        _, _, _, winner = score_state(x, y)
        if winner is not None:
            return float(winner)
        return (reserve * map_probability(x+1, y, .5, .5)
                + (1-reserve) * map_probability(x, y+1, .5, .5))

    neutral = current * after_round(a+1, b) + (1-current) * after_round(a, b+1)
    return prior * neutral / (prior * neutral + (1-prior) * (1-neutral))


def equipment_probability(a, b, prior, value_a, value_b):
    """Unfitted sensitivity scenario for one round, using team loadout values."""
    if any(type(v) is not int or not 0 <= v <= MAX_CASH for v in (value_a, value_b)):
        raise ValueError('Стоимость снаряжения команды должна быть целой суммой от 0 до 100 000.')
    baseline = map_probability(a, b, prior, .5)
    if value_a == value_b or score_state(a, b)[3] is not None:
        return baseline
    q = .5 + .30 * tanh((value_a - value_b) / 10_000)
    neutral = q * map_probability(a+1, b, .5, .5) + (1-q) * map_probability(a, b+1, .5, .5)
    return prior * neutral / (prior * neutral + (1-prior) * (1-neutral))

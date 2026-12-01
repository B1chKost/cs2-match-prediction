from io import BytesIO
from pathlib import Path
import sys

from PIL import Image
import pytest


SAMPLES = Path(__file__).resolve().parents[1] / 'screen_live_utility'


def sample(number):
    return next(SAMPLES.glob(f'*({number}).png')).read_bytes()


@pytest.mark.fast
@pytest.mark.parametrize('number,side,row,expected', [
    (35, 0, 2, 'Desert Eagle'), (35, 0, 3, 'Five-SeveN'),
    (35, 0, 4, 'Five-SeveN'), (41, 0, 0, 'Dual Berettas'), (34, 1, 3, 'MP7'),
    (47, 1, 0, 'MP9'), (47, 1, 3, 'FAMAS'),
    (43, 0, 2, 'Glock-18'), (46, 1, 2, 'USP-S'),
    (42, 0, 1, 'Tec-9'), (35, 0, 0, None),
])
def test_new_broadcast_weapons(number, side, row, expected):
    from app.live_hud import read_hud

    hud = read_hud(sample(number), recognize=lambda _: [])
    assert hud['teams'][side]['players'][row]['weapon'] == expected


@pytest.mark.fast
@pytest.mark.parametrize('side', [0, 1])
def test_famas_game_icon_on_both_sides_of_hud(side):
    from base64 import b64decode
    import numpy as np
    from app.live_hud import read_hud
    # Independently rasterized game icon at a different size from the reference.
    packed = 'AAP//wAAAf//wB9/wABwH//gADAP/////Af///////////4B//z//gD/fH4AAD48fwAAAB44AAAADxwAAAAHjAAAAAPAAAAAAcAAAAA='
    mask = np.unpackbits(np.frombuffer(b64decode(packed), dtype='uint8'), count=15*41).reshape(15,41)
    frame = Image.open(BytesIO(sample(8))).convert('RGB')
    x = 118 if side == 0 else 1702
    color = (29, 109, 182) if side == 0 else (203, 88, 27)
    frame.paste(color, (x, 620, x+100, 642))
    ink = Image.fromarray((mask if side == 0 else mask[:, ::-1])*255)
    frame.paste((225,225,225), (x+35,624,x+76,639), ink)
    buf = BytesIO()
    frame.save(buf, 'PNG')
    result = read_hud(buf.getvalue(), recognize=lambda _: [])
    assert result['teams'][side]['players'][0]['weapon'] == 'FAMAS'


@pytest.mark.fast
@pytest.mark.parametrize('number, side, row, weapon', [
    (17, 1, 4, 'MAC-10'), (18, 0, 1, 'MP9'),
    (18, 1, 0, 'SSG 08'), (25, 0, 0, 'MP7'),
    (19, 0, 2, 'R8 Revolver'),
])
def test_additional_weapons_in_broadcast_cards(number, side, row, weapon):
    from app.live_hud import read_hud
    result = read_hud(sample(number), recognize=lambda _: [])
    assert result['teams'][side]['players'][row]['weapon'] == weapon


@pytest.mark.fast
@pytest.mark.parametrize('number, side, row, expected', [
    (24, 1, 0, 'Tec-9'), (24, 1, 1, 'Galil AR'),
    (32, 0, 2, 'Galil AR'), (32, 1, 0, 'M4A4'), (30, 1, 0, 'M4A4'),
    (20, 0, 0, 'M4A1-S'), (30, 0, 0, 'AK-47'),
])
def test_weapon_silhouettes_on_other_broadcast_frames(number, side, row, expected):
    from app.live_hud import read_hud
    result = read_hud(sample(number), recognize=lambda _: [])
    assert result['teams'][side]['players'][row]['weapon'] == expected


@pytest.mark.fast
def test_team_grenades_include_readable_slots_on_partial_cards():
    from app.live_hud import team_utility

    players = [{'slots': slots} for slots in [
        ['flash', 'flash', None, 'empty'], ['smoke', 'molotov', 'empty', 'empty'],
        ['he', 'incendiary', 'decoy', 'empty'], [None] * 4, ['empty'] * 4]]
    assert team_utility(players) == {
        'counts': {'flash': 2, 'smoke': 1, 'molotov': 1, 'he': 1, 'incendiary': 1, 'decoy': 1},
        'unread_slots': 5}


@pytest.mark.fast
def test_team_utility_visible_with_hidden_score(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app import hud_panel

    monkeypatch.setattr(hud_panel, 'clipboard_image', lambda key: sample(12))
    from app.live_hud import read_hud
    monkeypatch.setattr(hud_panel, 'read_hud', lambda raw: read_hud(raw, recognize=lambda _: []))
    app = AppTest.from_string(
        "from app.match_workbench import live_panel\nlive_panel(['A','B'], .5, 'manual_live')").run()
    assert not app.exception
    assert sum('Гранаты команды' in item.value for item in app.markdown) == 2
    assert all('Слот 1' not in element.value.columns for element in app.dataframe)


@pytest.mark.fast
def test_invalid_and_unrecognised_frames_do_not_supply_economy():
    from app.live_hud import read_hud

    blank = BytesIO()
    Image.new('RGB', (1280, 720), 'black').save(blank, 'PNG')
    for content in (blank.getvalue(), b'broken', b''):
        with pytest.raises(ValueError):
            read_hud(content)


@pytest.mark.fast
def test_orientation_is_bound_to_both_selected_teams():
    from app.live_hud import team_order

    assert team_order(['FaZe Clan', 'GOSH'], ['GOSH', 'FaZe']) == (1, 0)
    assert team_order(['FaZe Clan', 'GOSH'], ['FaZe', 'GOSH']) == (0, 1)
    for sides in ([None, 'GOSH'], ['FaZe', 'Spirit'], ['FaZe', 'FaZe']):
        assert team_order(sides, ['FaZe', 'GOSH']) is None


@pytest.mark.fast
@pytest.mark.parametrize('number,score,side,utility', [
    (8, (9, 2), 'CT', {'incendiary': 1, 'smoke': 1, 'flash': 1, 'he': 1}),
    (10, (10, 2), 'T', {}),
])
def test_real_hud_pixel_fields_without_system_ocr(number, score, side, utility):
    from app.live_hud import read_hud

    result = read_hud(sample(number), recognize=lambda sheet: [])
    assert tuple(t['score'] for t in result['teams']) == score
    assert result['teams'][0]['side'] == side
    assert result['teams'][0]['players'][0]['utility'] == utility


@pytest.mark.fast
def test_scaled_ad_and_occluded_card_are_detected_from_pixels():
    from app.live_hud import read_hud

    img = Image.open(BytesIO(sample(9))).resize((1280, 720))
    buf = BytesIO()
    img.save(buf, 'PNG')
    result = read_hud(buf.getvalue(), recognize=lambda sheet: [])
    left, right = result['teams']
    assert (left['score'], right['score']) == (10, 2)
    assert left['players'][0]['name'] is None
    assert left['players'][0]['cash'] is None
    assert len(right['players']) == 5


@pytest.mark.fast
def test_one_hidden_grenade_slot_does_not_erase_the_other_three():
    from app.live_hud import read_hud

    img = Image.open(BytesIO(sample(8))).convert('RGB')
    img.paste((0, 0, 0), (145, 589, 163, 615))
    buf = BytesIO()
    img.save(buf, 'PNG')
    player = read_hud(buf.getvalue(), recognize=lambda sheet: [])['teams'][0]['players'][0]
    assert player['slots'] == [None, 'smoke', 'flash', 'he']


@pytest.mark.fast
def test_history_tiles_and_hidden_scoreboard_are_distinct():
    from app.live_hud import read_hud

    for frame, expected in [(7, [9, 1]), (12, [None, None])]:
        result = read_hud(sample(frame), recognize=lambda sheet: [])
        assert [t['score'] for t in result['teams']] == expected


@pytest.mark.fast
def test_cash_requires_agreement_and_does_not_invent_zero():
    from app.hud_text import read_amount

    assert read_amount(['$700', '$1700', '$1,700'], 16_000) == 1700
    assert read_amount(['$700', '$1700'], 16_000) is None
    assert read_amount(['SO', '$0'], 16_000) == 0
    assert read_amount([], 16_000) is None


@pytest.mark.fast
def test_partial_card_preserves_visible_gun_and_grenades():
    from app.live_hud import read_hud

    team = read_hud(sample(9), recognize=lambda sheet: [])['teams'][0]
    assert team['players'][0]['weapon'] == 'Glock-18'
    assert team['players'][0]['slots'][-2:] == ['flash', 'flash']
    assert team['players'][1]['slots'][-1] == 'smoke'


@pytest.mark.fast
def test_selected_player_expanded_hud_uses_shifted_icon_slots():
    from app.live_hud import read_hud

    player = read_hud(sample(11), recognize=lambda sheet: [])['teams'][1]['players'][3]
    assert player['slots'] == ['smoke', 'empty', 'empty', 'empty']


@pytest.mark.fast
def test_nickname_digit_is_disambiguated_by_the_printed_glyph():
    from app.live_hud import printed_nick
    import numpy as np

    frame = np.asarray(Image.open(BytesIO(sample(8))).convert('RGB'))
    y = round(555+4*101.85)
    patch = frame[y+7:y+37, 1791:1874]
    assert printed_nick(['slmple', 'slmple'], patch) == 's1mple'
    assert printed_nick([], patch) is None


@pytest.mark.fast
def test_missing_text_engine_keeps_fields_read_directly_from_pixels(monkeypatch):
    from app import live_hud

    def unavailable(sheet):
        raise RuntimeError('English OCR unavailable')

    monkeypatch.setattr(live_hud, 'windows_words', unavailable)
    result = live_hud.read_hud(sample(8))
    assert result['text_error'] and result['teams'][0]['name'] is None
    assert result['teams'][0]['score'] == 9
    assert result['teams'][1]['players'][0]['slots'][:2] == ['flash', 'flash']


@pytest.mark.fast
def test_live_screen_retains_readable_inputs_when_score_is_hidden(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app import hud_panel

    image = sample(12)
    hud = {'teams': [dict(name=name, side=side, score=None, loss_bonus=bonus, equipment=gear,
                           players=[dict(name=None, cash=0 if i == 0 else None, weapon=None,
                                         slots=[None]*4, utility=None) for i in range(5)])
                     for name, side, bonus, gear in [('Alpha', 'T', 1400, 26100), ('Bravo', 'CT', 2400, 10000)]],
           'score_source': None}
    monkeypatch.setattr(hud_panel, 'clipboard_image', lambda key: image)
    calls = []
    monkeypatch.setattr(hud_panel, 'read_hud', lambda data: calls.append(1) or hud)
    app = AppTest.from_string(
        "from app.match_workbench import live_panel\nlive_panel(['Bravo', 'Alpha'], .5, 'capture')").run()
    assert not app.exception
    scores = [n for n in app.number_input if 'Раунды' in n.label]
    assert [n.value for n in scores] == [None, None]
    assert [n.value for n in app.number_input if 'Стоимость' in n.label] == [10000, 26100]
    scores[0].set_value(4)
    scores[1].set_value(4)
    app.run()
    assert not app.exception and calls == [1]
    assert [n.value for n in app.number_input if 'Раунды' in n.label] == [4, 4]
    assert app.radio[0].value == 'Только счёт'
    image = sample(11)
    for team in hud['teams']:
        team['equipment'] = None
    app.run()
    assert not app.exception and calls == [1, 1]
    assert all(n.value is None for n in app.number_input if 'Стоимость' in n.label or 'Раунды' in n.label)


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != 'win32', reason='Exercises the native Windows.Media.Ocr backend.')
def test_scoreboard_frame_without_gear_or_bonus():
    from app.live_hud import read_hud
    result = read_hud((SAMPLES/'img.png').read_bytes())
    assert [(t['name'], t['score'], t['equipment'], t['loss_bonus']) for t in result['teams']] == [
        ('IMP', 2, None, None), ('FLY', 4, None, None)]


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != 'win32', reason='Exercises the native Windows.Media.Ocr backend.')
def test_native_text_on_all_six_broadcast_frames():
    from app.live_hud import read_hud, team_order

    names = ['Neityu', 'JBOEN', 'Twistzz', 'frozen', 'jcobbb',
             'mzinho', 'Senzu', 'Magisk', 'asap', 's1mple']
    frames = [
        (7, [9, 1], [26750, 21150], [1400, 3400], [9150,8250,5550,13350,6850,4950,900,1000,1250,400]),
        (8, [9, 2], [31650, 27550], [1900, 2900], [5050,1700,2650,7750,2350,2750,0,2500,150,2200]),
        (9, [10, 2], [4600, 4200], [1900, 1900], [None,None,50,150,150,150,150,0,150,150]),
        (10, [10, 2], [4600, 4200], [1900, 1900], [150,100,50,150,150,150,150,0,150,150]),
        (11, [11, 3], [None, None], [None, None], [400,2150,1850,250,150,50,50,50,150,150]),
        (12, [None, None], [26100, 10000], [1400, 2400], [3950,5300,4200,3200,3100,100,0,0,50,0]),
    ]
    for n, score, gear, bonus, cash in frames:
        result = read_hud(sample(n))
        assert result['text_error'] is None
        teams = result['teams']
        assert team_order([t['name'] for t in teams], ['FaZe', 'GOSH']) == (0, 1), n
        assert [t['score'] for t in teams] == score, n
        assert [t['equipment'] for t in teams] == gear, n
        assert [t['loss_bonus'] for t in teams] == bonus, n
        players = [p for t in teams for p in t['players']]
        assert [p['name'] for p in players] == ([None, None]+names[2:] if n == 9 else names), n
        assert [p['cash'] for p in players] == cash, n

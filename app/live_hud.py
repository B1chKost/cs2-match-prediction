"""Read the PGL spectator HUD. All geometry is in the 1920×1080 broadcast viewport."""
from base64 import b64decode
from collections import Counter, defaultdict
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.hud_text import TextFields, consensus, read_amount, windows_words

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 12_000_000
SLOT_X = ((154, 172, 190, 208), (1711, 1729, 1747, 1765))


def team_order(read, selected):
    def tag(name):
        return re.sub(r'(?:clan|esports)$', '', re.sub(r'[^\w]', '', (name or '').casefold()))
    observed, expected = list(map(tag, read)), list(map(tag, selected))
    if len(set(expected)) == 2 and all(expected):
        for order in ((0, 1), (1, 0)):
            if [observed[i] for i in order] == expected:
                return order
    return None


def _side(pixel):
    red, green, blue = (int(v) for v in pixel)
    if blue > red+58 and green > red+18 and blue > 100:
        return 'CT'
    if red > blue+65 and red > green+39 and red > 117:
        return 'T'
    return None


def _viewport(content):
    if not content or len(content) > MAX_BYTES:
        raise ValueError('Нужен кадр PNG, JPEG или WebP размером до 12 МБ.')
    try:
        with Image.open(BytesIO(content)) as im:
            if (im.format not in {'PNG', 'JPEG', 'WEBP'} or im.width*im.height > MAX_PIXELS
                    or im.width < 800 or abs(im.width/im.height-16/9) > .04):
                raise ValueError('Для HUD PGL нужен кадр 16:9 шириной от 800 пикселей до 12 Мп.')
            im = im.convert('RGB').resize((1920, 1080), Image.Resampling.BILINEAR)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Не удалось прочитать изображение.') from exc
    # The sponsored layout anchors the scaled viewport to the upper right corner.
    # Validate it on independent player bars, even when the team summary is hidden.
    for x, height in ((0, 1080), (370, 874)):
        view = im if x == 0 else im.crop((x, 0, x+1553, height)).resize((1920, 1080), Image.Resampling.BILINEAR)
        a = np.asarray(view)
        sides = []
        for anchor in (120, 1810):
            votes = Counter(_side(np.median(a[y:y+3, anchor:anchor+12], axis=(0, 1)))
                            for y in [620, 722, 824, 926, 1028])
            votes.pop(None, None)
            sides.append(votes.most_common(1)[0][0] if votes and max(votes.values()) >= 3 else None)
        if set(sides) == {'CT', 'T'}:
            return a, sides
    raise ValueError('HUD PGL не найден. Нужен полный кадр с боковыми карточками игроков.')


def hud_detail(content):
    """Compact original HUD pixels for checking readings, including partial cards."""
    a, _ = _viewport(content)
    detail = Image.new('RGB', (960, 420), '#16181c')
    for side, (x, team_x) in enumerate(((40, 294), (1680, 1301))):
        dx = side*480
        team = Image.fromarray(a[939:1056, team_x:team_x+326])
        detail.paste(team, (dx, 0))
        for row in range(5):
            y = round(555+101.85*row)
            card = Image.fromarray(a[y:y+95, x:x+200])
            detail.paste(card, (dx+(row%2)*216, 122+(row//2)*98))
    buf = BytesIO()
    detail.save(buf, 'JPEG', quality=91)
    return buf.getvalue()


def _trim(mask):
    rows, cols = np.nonzero(mask)
    if len(rows):
        return mask[rows.min():rows.max()+1, cols.min():cols.max()+1]
    return mask[:0, :0]


@lru_cache(maxsize=1)
def _symbols():
    entries = json.loads(Path(__file__).with_name('hud_symbols.json').read_text(encoding='utf-8-sig'))
    symbols = {}
    for kind, glyphs in entries.items():
        symbols[kind] = []
        for name, height, width, encoded in glyphs:
            mask = np.unpackbits(np.frombuffer(b64decode(encoded), dtype='uint8'),
                                 count=height*width).reshape(height, width).astype(bool)
            symbols[kind].append((name, width/height, _normalize(mask)))
    return symbols


def _normalize(mask):
    return np.asarray(Image.fromarray(mask.astype('uint8') * 255).resize(
        (40, 32), Image.Resampling.BILINEAR)) > 110


def _identify(kind, mask, threshold):
    mask = _trim(mask)
    if not mask.size:
        return None
    aspect = mask.shape[1] / mask.shape[0]
    normalized = _normalize(mask)
    ranked = {}
    for name, ref_aspect, ref in _symbols()[kind]:
        overlap = np.sum(normalized & ref) / np.sum(normalized | ref)
        quality = overlap * min(aspect/ref_aspect, ref_aspect/aspect)**.55
        ranked[name] = max(ranked.get(name, 0), quality)
    ordered = sorted(ranked, key=ranked.get, reverse=True)
    first = ordered[0]
    if kind == 'weapon' and first == 'Glock-18':
        # Several compact pistols have nearly the same outline at HUD resolution.
        threshold = max(threshold, .83)
    if ranked[first] >= threshold and (len(ordered) == 1 or ranked[first]-ranked[ordered[1]] > .025):
        return first
    return None


def _digit_masks(rgb):
    c = rgb.astype('int16')
    mask = (np.ptp(c, axis=2) > 56) & (c.max(2) > 113)
    active = mask.any(axis=0)
    edges = np.diff(np.r_[False, active, False].astype(int))
    return [_trim(mask[:, start:end]) for start, end in zip(np.where(edges==1)[0], np.where(edges==-1)[0])
            if end-start >= 5]


def _score(crop):
    masks = _digit_masks(crop)
    if not 1 <= len(masks) <= 2 or any(m.shape[0] < 43 for m in masks):
        return None
    digits = [_identify('score', m, .68) for m in masks]
    return int(''.join(digits)) if all(d is not None for d in digits) else None


def _history_score(a):
    # The history panel shows one coloured win tile per completed round.
    if np.mean(a[140:240, 730:1270].max(2) < 100) < .52:
        return (None, None)
    score = [0, 0]
    gap = False
    for col in range(24):
        x = round(739.5 + 23.9*col + (25 if col >= 12 else 0))
        wins = []
        for y in (164, 226):
            box = a[y-9:y+10, x-9:x+10].astype(int)
            red, green, blue = box.transpose(2, 0, 1)
            coloured = ((blue-red > 60) & (blue > 155) & (green > red+22)
                        | (red-blue > 80) & (red > 175) & (red > green+32))
            wins.append(coloured.mean() > .42)
        if sum(wins) > 1 or (any(wins) and gap):
            return (None, None)
        if any(wins):
            score[wins.index(True)] += 1
        else:
            gap = True
    return tuple(score) if sum(score) else (None, None)


def _utility_mask(a, side, row, slot, offset=0):
    x, y = SLOT_X[side][slot]+offset, round(601.5+101.85*row)
    col = a[y-12:y+13, x-9:x+9].astype(int)
    return col.max(2) > 116


def _slots(a, side, row, offset):
    slots = []
    for slot in range(4):
        mask = _trim(_utility_mask(a, side, row, slot, offset))
        if not mask.size or (mask.shape[0] <= 6 and mask.shape[1] <= 7):
            x, y = SLOT_X[side][slot]+offset, round(601.5+101.85*row)
            patch = a[y-10:y+10, x-7:x+8].astype(int)
            background = np.median(patch.max(2))
            centre = patch[6:15, 3:12].max(2).max()
            slots.append('empty' if background < 115 and centre > background+18 else None)
            continue
        slots.append(_identify('utility', mask, .56))
    return slots


def _gun_mask(a, side, row, offset=0):
    y = round(617+101.85*row)
    x, end = (118, 220) if side == 0 else (1702, 1802)
    area = a[y+3:y+25, x+offset:end+offset].astype(int)
    # White and inactive grey versions of the same icon sit on a saturated health bar.
    mask = np.ptp(area, axis=2) < 73
    return mask if side == 0 else np.fliplr(mask)


def _player(a, side, row, fields):
    y = round(555+101.85*row)
    x, end = (47, 130) if side == 0 else (1791, 1874)
    body = a[y+8:y+57, x:end].astype(int)
    normal = (np.ptp(body, axis=2) > 50).mean() < .18
    median = np.median(body, axis=(0, 1))
    highlighted = _side(median) and min(median[0], median[1]) >= 16 and np.max(body.std(axis=(0, 1))) < 43
    name_visible = (normal or highlighted) and (body.max(2) < 125).mean() > .49
    if name_visible:
        name_area = a[y+7:y+37, x:end]
        if highlighted:
            # Highlighted names are cyan on a blue gradient. Remove the column background.
            blue = name_area[:, :, 2].astype(float)
            glyph = np.clip((blue-np.percentile(blue, 20, axis=0))*2, 0, 255).astype('uint8')
            name_area = np.repeat(glyph[:, :, None], 3, axis=2)
        fields.add((side, row, 'name'), name_area)
        money = a[y+37:y+59, x:end]
        if highlighted:
            ink = money.min(2).astype(float)
            ink = np.clip((ink-np.percentile(ink, 20, axis=0))*2, 0, 255).astype('uint8')
            money = np.repeat(ink[:, :, None], 3, axis=2)
        fields.add((side, row, 'cash'), money)
    offset = (13 if side == 0 else -13) if highlighted else 0
    slots = _slots(a, side, row, offset)
    counts = None if None in slots else dict(Counter(s for s in slots if s != 'empty'))
    gun = _gun_mask(a, side, row, offset)
    return dict(name=None, cash=None, utility=counts, slots=slots,
                weapon=_identify('weapon', gun if name_visible else gun[:, 23:], .77))


def _name(text):
    if text and len(text) <= 24 and re.search(r'[\w]', text):
        return text.strip()
    return None


def team_utility(players):
    slots = Counter(slot for player in players for slot in player['slots'])
    unread = slots.pop(None, 0)
    slots.pop('empty', None)
    return {'counts': dict(slots), 'unread_slots': unread}


def printed_nick(versions, pixels):
    """Disambiguate the HUD's flagged digit 1 from OCR l/I using the same frame."""
    names = [text for text in map(_name, versions) if text]
    if not names or not any(re.search(r'[lIi]', name) for name in names):
        return consensus(names)
    ink = _trim(pixels.min(2) > 145)
    one = np.zeros((15, 7), dtype=bool)
    one[0, 2:] = one[1:4, :] = one[4:, 3:] = True
    if ink.shape[0] < 15 or ink.shape[1] < 7:
        return consensus(names)
    windows = np.lib.stride_tricks.sliding_window_view(ink, one.shape)
    fit = np.sum(windows & one, axis=(-1, -2)) / np.sum(windows | one, axis=(-1, -2))
    locations = np.where(fit.max(axis=0) >= .88)[0]
    corrected = []
    for name in names:
        chars = list(name)
        for x in locations:
            pos = min(len(chars)-1, int((x+3.5)/ink.shape[1]*len(chars)))
            if chars[pos] in 'lIi':
                chars[pos] = '1'
        corrected.append(''.join(chars))
    return consensus(corrected)


def read_hud(content, *, recognize=None):
    """Read a fresh frame, leaving unavailable or ambiguous fields as None."""
    a, sides = _viewport(content)
    fields = TextFields()
    score_crops = [a[44:114, 816:907], a[44:114, 1018:1107]]
    scores = [_score(crop) for crop in score_crops]
    numbered = any(_digit_masks(crop) for crop in score_crops)
    if not numbered:
        scores = list(_history_score(a))
    teams = []
    for side in range(2):
        header = a[944:951, 445:465] if side == 0 else a[944:951, 1450:1470]
        summary = _side(np.median(header, axis=(0, 1))) == sides[side]
        if numbered:
            x, end = (710, 814) if side == 0 else (1110, 1209)
        else:
            x, end = (627, 716) if side == 0 else (1199, 1291)
        fields.add((side, 'tag'), a[43:85, x:end])
        if summary:
            start, end = (298, 582) if side == 0 else (1338, 1622)
            fields.add((side, 'team'), a[941:966, start:end])
            equip, loss = ((479, 595), (345, 453)) if side == 0 else ((1334, 1464), (1478, 1580))
            fields.add((side, 'equipment'), a[1011:1037, equip[0]:equip[1]])
            fields.add((side, 'bonus'), a[1011:1037, loss[0]:loss[1]])
        if numbered and scores[side] is None:
            fields.add((side, 'score'), score_crops[side], coloured=True)
        teams.append(dict(name=None, side=sides[side], score=scores[side], loss_bonus=None,
                          equipment=None, players=[_player(a, side, row, fields) for row in range(5)]))
        teams[-1]['utility'] = team_utility(teams[-1]['players'])
    text = defaultdict(list)
    text_error = None
    try:
        text = fields.read(recognize or windows_words)
        fields.recheck_players(text, recognize or windows_words)
    except (RuntimeError, OSError) as exc:
        text_error = str(exc)
    for i, team in enumerate(teams):
        tag = consensus(map(_name, text[i, 'tag']))
        full = consensus(map(_name, text[i, 'team']))
        team['name'] = full if not tag or (full or '').casefold() == (tag+' Clan').casefold() else tag
        team['equipment'] = read_amount(text[i, 'equipment'], 100_000)
        team['loss_bonus'] = read_amount(text[i, 'bonus'], 3400, (1400, 1900, 2400, 2900, 3400))
        if team['score'] is None:
            team['score'] = consensus(int(v) for v in text[i, 'score'] if re.fullmatch(r'\d{1,2}', v))
        for j, player in enumerate(team['players']):
            y = round(555+101.85*j)
            x, end = (47, 130) if i == 0 else (1791, 1874)
            player['name'] = printed_nick(text[i, j, 'name'], a[y+7:y+37, x:end])
            player['cash'] = read_amount(text[i, j, 'cash'], 16_000)
    return {'teams': teams, 'text_error': text_error,
            'score_source': 'digits' if numbered else 'history' if scores[0] is not None else None}

"""One local OCR pass over all isolated text fields of a spectator frame."""
import asyncio
from collections import Counter, defaultdict
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CELL_WIDTH = 350
CELL_HEIGHT = 74
CONTRASTS = ((64, 206), (86, 185), (100, 220), (72, 193), (55, 172))


def windows_words(sheet):
    try:
        from winrt.windows.globalization import Language
        from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
        from winrt.windows.media.ocr import OcrEngine
        from winrt.windows.storage.streams import DataWriter
    except ImportError as exc:
        raise RuntimeError('Для чтения текста установите зависимости Windows OCR проекта.') from exc

    async def recognize():
        engine = OcrEngine.try_create_from_language(Language('en-US'))
        if engine is None:
            raise RuntimeError('Установите английский пакет распознавания текста Windows.')
        writer = DataWriter()
        try:
            writer.write_bytes(sheet.tobytes())
            bitmap = SoftwareBitmap.create_copy_from_buffer(
                writer.detach_buffer(), BitmapPixelFormat.GRAY8, *sheet.size)
            try:
                result = await engine.recognize_async(bitmap)
                return [(word.text, word.bounding_rect.x + word.bounding_rect.width / 2,
                         word.bounding_rect.y + word.bounding_rect.height / 2)
                        for line in result.lines for word in line.words]
            finally:
                bitmap.close()
        finally:
            writer.close()

    return asyncio.run(recognize())


class TextFields:
    def __init__(self):
        self.cells = []

    def add(self, key, pixels, *, coloured=False):
        channel = pixels.max(axis=2) if coloured else pixels.min(axis=2)
        self.cells.append((key, channel.astype(float)))

    def read(self, recognize):
        if not self.cells:
            return defaultdict(list)
        sheet = Image.new('L', (CELL_WIDTH * 2 * len(CONTRASTS), CELL_HEIGHT * ((len(self.cells)+1)//2)), 255)
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=30)
        for i, (_, channel) in enumerate(self.cells):
            for version, (low, high) in enumerate(CONTRASTS):
                glyphs = 255 - np.clip((channel-low) * 255/(high-low), 0, 255).astype('uint8')
                bounds = Image.fromarray(glyphs < 150).getbbox()
                if not bounds:
                    continue
                crop = Image.fromarray(glyphs)
                native = version == 3
                if not native:
                    crop = crop.crop(bounds)
                factor = min((56 if native else 37)/crop.height, (CELL_WIDTH-70)/crop.width)
                crop = crop.resize((max(1, round(crop.width*factor)), max(1, round(crop.height*factor))),
                                   Image.Resampling.BICUBIC)
                x = ((i%2)*len(CONTRASTS)+version)*CELL_WIDTH
                y = (i//2)*CELL_HEIGHT
                # A separate printed prefix helps the engine detect short isolated tokens.
                draw.text((x+1, y+10), 'ID', font=font, fill=25)
                sheet.paste(crop, (x+55, y+14))
        groups = defaultdict(list)
        for word, x, y in recognize(sheet):
            if 0 <= x < sheet.width and x % CELL_WIDTH >= 49 and 0 <= y < sheet.height:
                col, version = divmod(int(x//CELL_WIDTH), len(CONTRASTS))
                index = int(y//CELL_HEIGHT)*2 + col
                if index < len(self.cells):
                    groups[self.cells[index][0], version].append((x, word))
        result = defaultdict(list)
        for (key, _), words in groups.items():
            result[key].append(' '.join(word for _, word in sorted(words)))
        return result

    def recheck_players(self, result, recognize):
        """Re-read disputed text on the same cell after subtracting its background."""
        retry = TextFields()
        for key, channel in self.cells:
            if key[-1] == 'name':
                needed = len(set(result[key])) != 1
            elif key[-1] == 'cash':
                needed = read_amount(result[key], 16_000) is None
            else:
                continue
            if needed:
                ink = np.clip((channel-np.percentile(channel, 10, axis=0))*1.2, 0, 255)
                retry.cells.append((key, ink))
        for key, extra in retry.read(recognize).items():
            result[key].extend(extra)


def amount(text, maximum):
    # A numeric zero explicitly printed on the HUD is a valid observation.
    if not text:
        return None
    # S and O routinely occur in place of the currency sign, 5 and 0 in these boxes.
    text = re.sub(r'^S\s*(?=[\dSO])', '$', text.strip().upper()).replace('O', '0').replace('S', '5')
    match = re.fullmatch(r'\s*\$?\s*(\d{1,3}(?:[, .]\d{3})+|\d{1,6})\s*', text)
    if match:
        value = int(re.sub(r'\D', '', match[1]))
        if value <= maximum and value % 50 == 0:
            return value
    return None


def consensus(values):
    counts = Counter(v for v in values if v is not None).most_common(2)
    if counts and (len(counts) == 1 or counts[0][1] > counts[1][1]):
        return counts[0][0]
    return None


def read_amount(versions, maximum, allowed=None):
    values = [amount(s, maximum) for s in versions]
    return consensus(v for v in values if allowed is None or v in allowed)

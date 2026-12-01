"""Measure fresh HUD reads and browser paste-to-form latency on the supplied PGL frames."""
import argparse
import csv
from hashlib import sha256
from math import ceil
from pathlib import Path
from time import perf_counter

from app.live_hud import read_hud


def percentile(values, q):
    return sorted(values)[ceil(len(values)*q)-1]


def benchmark_browser(fixtures, samples, url):
    from playwright.sync_api import sync_playwright

    results = []
    with sync_playwright() as pw, pw.chromium.launch(channel='chrome', headless=True) as browser:
        page = browser.new_page(viewport={'width': 1600, 'height': 1000})
        page.goto(url)
        select = page.get_by_test_id('stSelectbox').first
        select.locator('input').click(timeout=90000)
        page.get_by_role('option', name='Ввести вероятность вручную').click()
        paste = page.frame_locator('iframe[title*="live_hud_paste"]').locator('#zone')
        paste.wait_for(timeout=60000)
        # Stage images before starting the clock. Dispatch a browser paste with an image File.
        # No operating-system clipboard, API credentials or real bets are involved.
        page.evaluate("""() => {
          const input = document.createElement('input');
          input.type = 'file'; input.multiple = true; input.id = 'benchmark-fixtures';
          input.hidden = true; document.body.appendChild(input);
        }""")
        page.locator('#benchmark-fixtures').set_input_files([str(path.resolve()) for path in fixtures])
        for i in range(samples):
            index = i % len(fixtures)
            digest = sha256(fixtures[index].read_bytes()).hexdigest()[:20]
            # The right team's editable grid is the last extracted field.
            selector = '.st-key-manual_live_'+digest+'_1players'
            elapsed = page.evaluate("""async ([index, selector]) => {
              const file = document.querySelector('#benchmark-fixtures').files[index];
              const zone = document.querySelector('iframe[title*="live_hud_paste"]').contentDocument.querySelector('#zone');
              const transfer = new DataTransfer(); transfer.items.add(file); zone.focus();
              const started = performance.now();
              zone.dispatchEvent(new ClipboardEvent('paste', {bubbles:true, cancelable:true, clipboardData:transfer}));
              while(!document.querySelector(selector+' canvas')){
                if(performance.now()-started>15000) throw Error('Timed out waiting for the editable players grid');
                await new Promise(resolve=>setTimeout(resolve,12));
              }
              await new Promise(requestAnimationFrame);
              return (performance.now()-started)/1000;
            }""", [index, selector])
            results.append(elapsed)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=30)
    parser.add_argument('--directory', type=Path, default=Path('screen_live_utility'))
    parser.add_argument('--url', help='Open local Streamlit URL with ?view=live in a fresh Chrome profile.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.directory.glob('*.png'))
    if len(files) < 2 or args.samples < 2:
        parser.error('Provide at least two images and two measurements.')
    local = []
    for i in range(args.samples):
        data = files[i%len(files)].read_bytes()
        start = perf_counter()
        read_hud(data)
        local.append(perf_counter()-start)
    browser = benchmark_browser(files, args.samples, args.url) if args.url else [None]*args.samples
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['trial', 'file', 'ocr_seconds', 'paste_to_fields_seconds'])
        for i, (ocr, paste) in enumerate(zip(local, browser)):
            writer.writerow([i+1, files[i%len(files)].name, round(ocr, 4), round(paste, 4) if paste is not None else ''])
    for mode, times in [('OCR', local), ('browser', browser if args.url else [])]:
        if times:
            print(f'{mode} n={len(times)} p50={percentile(times,.5):.3f} p95={percentile(times,.95):.3f} max={max(times):.3f}')
    if args.url and percentile(browser, .95) > 5:
        raise SystemExit('P95 exceeds five seconds')


if __name__ == '__main__':
    main()

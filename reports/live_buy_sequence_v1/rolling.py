"""Reproduce the supplementary chronological blocks from the repository root via -m."""
import json
from pathlib import Path

import pandas as pd

from scripts.early_decomposition import chronological_split
from scripts.live_buy_sequence import metrics, predict, prepare, train_tables


def run():
    rows, _ = prepare()
    output = Path(__file__).with_name('rolling')
    blocks = []
    summary = {}
    for start, end in [('2026-03-30', '2026-04-06'), ('2026-04-06', '2026-04-12')]:
        train_end = pd.Timestamp(start) - pd.Timedelta(days=1)
        train, evaluation = chronological_split(rows, str(train_end.date()), start)
        last = evaluation.groupby('series').date.transform('max')
        evaluation = evaluation[last < pd.Timestamp(end, tz='UTC')]
        if set(train.series) & set(evaluation.series) or train.empty or evaluation.empty:
            raise ValueError('Invalid temporal block')
        chance, _ = train_tables(train)
        fields = ['a', 'b', 'cash', 'value_ct', 'value_t', 'strength_ct', 'strength_t']
        estimates = [predict(r, chance) for r in evaluation[fields].itertuples()]
        ids = evaluation[['series', 'map_id', 'date', 'checkpoint', 'y']].reset_index(drop=True)
        frame = pd.concat([ids, pd.DataFrame(estimates)], axis=1).assign(block=start)
        summary[start] = dict(train_series=train.series.nunique(), **metrics(frame))
        blocks.append(frame)
    frame = pd.concat(blocks, ignore_index=True)
    if frame.groupby('series').block.nunique().max() != 1 or frame.duplicated(['map_id', 'checkpoint']).any():
        raise ValueError('Overlapping evaluations')
    summary['pooled'] = metrics(frame)
    output.mkdir(exist_ok=False)
    frame.to_csv(output / 'predictions.csv', index=False)
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    run()

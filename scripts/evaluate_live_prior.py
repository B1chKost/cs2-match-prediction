"""Check score updates against a frozen out-of-fold prematch probability on the same maps."""
import json

import numpy as np
import pandas as pd

from scripts.live_map_score import map_probability
from scripts.top60_runtime import ROOT


def main():
    run = ROOT/'reports/live_map_score_20261118_v1'
    config = json.loads((run/'model.json').read_text())
    states = pd.read_csv(run/'checkpoints.csv')
    predictions = pd.read_csv(ROOT/'reports/vrs_residual_maps_20261117_v1/run/map_predictions.csv')
    priors = predictions.loc[(predictions.model == 'half_vrs_half_map_cb') & (predictions.fold == 3)]
    data = states.merge(priors[['id', 'y', 'series_id', 'p']], left_on='map_id', right_on='id', validate='many_to_one')
    assert (data.y_x == data.y_y).all() and (data.series == data.series_id).all() and not data.empty
    for name, q in [('trained', config['strength']), ('fair_round', .5)]:
        data[name] = [map_probability(r.a, r.b, r.p, q) for r in data.itertuples()]
    result = []
    for n, rows in data.groupby('round'):
        row = dict(round=int(n), maps=len(rows), series=rows.series.nunique())
        for name in ('p', 'fair_round', 'trained'):
            row[name] = float(-np.log(np.where(rows.y_x, rows[name], 1-rows[name])).mean())
        result.append(row)
    (run/'paired_prematch.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()

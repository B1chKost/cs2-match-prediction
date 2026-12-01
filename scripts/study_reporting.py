"""Reporting contracts for matched forecasts with shared decision times."""
import numpy as np


def comparison_blocks(frame, market_match_starts):
    if frame.empty or len(frame.unit.unique()) != 1 or len(frame.cohort.unique()) != 1:
        raise ValueError('Require one nonempty comparison cohort')
    if frame.unit.iloc[0] == 'map':
        return frame.series_id.astype(str).to_numpy()
    if frame.cohort.iloc[0] == 'market':
        dates=[]
        for key in frame.id:
            if int(key) not in market_match_starts:
                raise ValueError('Missing actual market match start')
            dates.append(str(market_match_starts[int(key)])[:10])
        return np.asarray(dates)
    return frame.start.str[:10].to_numpy()

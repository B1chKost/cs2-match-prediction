import math
import pandas as pd
from sqlalchemy import select

from .db import Match, Odds, Prediction, utcnow
from .modeling import forecast


def market(probability, odds_a, odds_b):
    if not all(math.isfinite(v) for v in (probability, odds_a, odds_b)) or not 0 <= probability <= 1 or min(odds_a, odds_b) <= 1:
        raise ValueError("Probability must be 0..1; finite decimal odds must exceed 1")
    ia, ib = 1/odds_a, 1/odds_b
    return {"a": {"implied": ia, "no_vig": ia/(ia+ib), "model": probability,
                  "difference": probability-ia/(ia+ib), "ev": probability*odds_a-1},
            "b": {"implied": ib, "no_vig": ib/(ia+ib), "model": 1-probability,
                  "difference": 1-probability-ib/(ia+ib), "ev": (1-probability)*odds_b-1},
            "overround": ia+ib-1}


def save_prediction(session, match, bookmaker=None, odds_a=None, odds_b=None, captured_at=None):
    p, name, version, warning, run = forecast(session, match)
    odds = None
    if odds_a is not None or odds_b is not None:
        market(p, odds_a, odds_b)
        if not bookmaker or not bookmaker.strip():
            raise ValueError("Bookmaker name required")
        captured_at = captured_at or utcnow()
        captured = pd.Timestamp(captured_at)
        if captured.tzinfo is None or captured > pd.Timestamp.now(tz="UTC") or captured >= pd.Timestamp(match.start):
            raise ValueError("Odds capture must be in the past, before match start, with timezone")
        odds = Odds(match_id=match.id, bookmaker=bookmaker.strip(), odds_a=odds_a, odds_b=odds_b, captured_at=captured.tz_convert("UTC").isoformat())
        session.add(odds)
        session.flush()
    prediction = Prediction(match_id=match.id, odds_id=odds.id if odds else None,
                            run_id=run.id if run else None, model_name=name, model_version=version,
                            probability_a=p, warning=warning)
    session.add(prediction)
    session.commit()
    return prediction


def history_frame(session, demo=False):
    rows = []
    for prediction, match in session.execute(select(Prediction, Match).join(Match, Match.id == Prediction.match_id).where(Match.demo == demo).order_by(Prediction.created_at.desc())):
        odds = session.get(Odds, prediction.odds_id) if prediction.odds_id else None
        row = {"prediction_id": prediction.id, "match_id": match.source_key, "start": match.start,
               "predicted_at": prediction.created_at, "p_a": prediction.probability_a,
               "model": prediction.model_name, "version": prediction.model_version,
               "outcome": prediction.outcome, "status": match.status, "demo": match.demo,
               "bookmaker": odds.bookmaker if odds else None,
               "odds_a": odds.odds_a if odds else None, "odds_b": odds.odds_b if odds else None,
               "odds_captured_at": odds.captured_at if odds else None, "warning": prediction.warning}
        if odds:
            calc = market(prediction.probability_a, odds.odds_a, odds.odds_b)
            row.update({"ev_a": calc["a"]["ev"], "ev_b": calc["b"]["ev"], "overround": calc["overround"]})
        rows.append(row)
    return pd.DataFrame(rows)

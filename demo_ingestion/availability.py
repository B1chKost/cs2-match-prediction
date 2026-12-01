import pandas as pd


def available_before(demo, prediction_time):
    """Conservative gate for future experiments; no backdated availability guesses."""
    target = pd.Timestamp(prediction_time)
    if target.tzinfo is None:
        raise ValueError("prediction_time requires timezone")
    publication = demo.published_at or demo.first_seen_at
    # No known publication => observed only when first indexed, not at match end.
    return bool(demo.played_at and publication and pd.Timestamp(demo.played_at) < target
                and pd.Timestamp(publication) < target)

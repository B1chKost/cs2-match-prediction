from pathlib import Path


def ensure_layout(root="data/demo_pipeline"):
    root = Path(root).resolve()
    for name in ("index", "raw", "parsed", "aggregated_features", "model_ready"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root

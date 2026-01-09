from __future__ import annotations
import numpy as np
import pandas as pd


def summarize_distances(distances: np.ndarray, threshold: float = 0.03):
    stats = {
        "count": int(len(distances)),
        "mean_m": float(distances.mean()),
        "median_m": float(np.median(distances)),
        "p95_m": float(np.percentile(distances, 95)),
        "max_m": float(distances.max()),
        "changed_ratio": float((distances > threshold).mean()),
        "threshold_m": threshold,
    }
    return stats


def export_csv(distances: np.ndarray, path):
    df = pd.DataFrame({
        "distance_m": distances
    })
    df.to_csv(path, index=False)

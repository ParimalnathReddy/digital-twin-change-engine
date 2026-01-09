from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Tuple
import numpy as np
import open3d as o3d


@dataclass(frozen=True)
class SuccessCriteria:
    min_fitness: float = 0.25
    max_rmse: float = 0.08


def evaluate_alignment(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    T: np.ndarray,
    max_corr: float,
) -> Dict[str, Any]:
    # Evaluate by transforming a copy
    src = o3d.geometry.PointCloud(source)
    src.transform(T)

    eval_res = o3d.pipelines.registration.evaluate_registration(src, target, max_corr)
    return {
        "fitness": float(eval_res.fitness),
        "rmse": float(eval_res.inlier_rmse),
        "max_corr": float(max_corr),
    }


def is_success(metrics: Dict[str, Any], crit: SuccessCriteria) -> Tuple[bool, str]:
    if metrics["fitness"] < crit.min_fitness:
        return False, f"fitness {metrics['fitness']:.3f} < {crit.min_fitness}"
    if metrics["rmse"] > crit.max_rmse:
        return False, f"rmse {metrics['rmse']:.3f} > {crit.max_rmse}"
    return True, "ok"

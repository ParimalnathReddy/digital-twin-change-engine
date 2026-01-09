from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Tuple
import numpy as np
import open3d as o3d


@dataclass(frozen=True)
class GICPConfig:
    max_corr_multiplier: float = 2.0


def refine_gicp(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    init_T: np.ndarray,
    voxel: float,
    cfg: GICPConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    max_corr = voxel * cfg.max_corr_multiplier

    # ensure normals exist (GICP benefits)
    if not source.has_normals():
        source.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3.0, max_nn=30)
        )
    if not target.has_normals():
        target.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3.0, max_nn=30)
        )

    result = o3d.pipelines.registration.registration_generalized_icp(
        source, target, max_corr, init_T
    )

    meta = {
        "voxel": voxel,
        "max_corr": max_corr,
        "fitness": float(result.fitness),
        "rmse": float(result.inlier_rmse),
        "method": "GICP",
    }
    return result.transformation, meta

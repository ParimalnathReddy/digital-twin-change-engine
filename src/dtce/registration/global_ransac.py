from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Dict, Any

import numpy as np
import open3d as o3d


@dataclass(frozen=True)
class RansacConfig:
    distance_multiplier: float = 1.5
    ransac_n: int = 4
    max_iterations: int = 100000
    confidence: float = 0.999


def _downsample_and_features(
    pcd: o3d.geometry.PointCloud,
    voxel: float,
) -> Tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    pcd_d = pcd.voxel_down_sample(voxel)

    # normals for FPFH
    pcd_d.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 2.0, max_nn=30)
    )

    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_d,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 5.0, max_nn=100),
    )
    return pcd_d, fpfh


def global_register_ransac(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel: float,
    cfg: RansacConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    src_d, src_f = _downsample_and_features(source, voxel)
    tgt_d, tgt_f = _downsample_and_features(target, voxel)

    dist_thresh = voxel * cfg.distance_multiplier

    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src_d,
        tgt_d,
        src_f,
        tgt_f,
        mutual_filter=True,
        max_correspondence_distance=dist_thresh,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=cfg.ransac_n,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_thresh),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(
            cfg.max_iterations, int(cfg.max_iterations * (1 - cfg.confidence))
        ),
    )

    meta = {
        "voxel": voxel,
        "dist_thresh": dist_thresh,
        "fitness": float(result.fitness),
        "rmse": float(result.inlier_rmse),
        "correspondence_set_size": int(len(result.correspondence_set)),
        "method": "FPFH+RANSAC",
        "src_down": int(len(src_d.points)),
        "tgt_down": int(len(tgt_d.points)),
    }
    return result.transformation, meta

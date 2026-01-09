from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import hashlib
import json

import numpy as np
import open3d as o3d


@dataclass(frozen=True)
class PreprocessConfig:
    voxel_size: float = 0.05
    normal_radius: float = 0.15
    normal_max_nn: int = 30
    max_points: int = 250000
    center: bool = True
    remove_statistical_outliers: bool = False
    nb_neighbors: int = 20
    std_ratio: float = 2.0


def _sha1_of_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _cache_key(src_path: Path, cfg: PreprocessConfig) -> str:
    # Stable cache key: file hash + config json
    file_hash = _sha1_of_file(src_path)
    cfg_json = json.dumps(cfg.__dict__, sort_keys=True).encode("utf-8")
    h = hashlib.sha1()
    h.update(file_hash.encode("utf-8"))
    h.update(cfg_json)
    return h.hexdigest()[:16]


def _cap_points(pcd: o3d.geometry.PointCloud, max_points: int) -> o3d.geometry.PointCloud:
    n = len(pcd.points)
    if n <= max_points:
        return pcd
    idx = np.random.choice(n, size=max_points, replace=False)
    return pcd.select_by_index(idx.tolist())


def preprocess_point_cloud(
    src_path: Path,
    cfg: PreprocessConfig,
) -> Tuple[o3d.geometry.PointCloud, Dict[str, Any]]:
    if not src_path.exists():
        raise FileNotFoundError(f"Input point cloud not found: {src_path}")

    pcd = o3d.io.read_point_cloud(str(src_path))
    if pcd.is_empty():
        raise ValueError(f"Loaded empty point cloud: {src_path}")

    meta: Dict[str, Any] = {
        "input_path": str(src_path),
        "input_points": int(len(pcd.points)),
        "voxel_size": cfg.voxel_size,
    }

    # Optional centering for numerical stability
    if cfg.center:
        pts = np.asarray(pcd.points)
        centroid = pts.mean(axis=0)
        pts = pts - centroid
        pcd.points = o3d.utility.Vector3dVector(pts)
        meta["centroid_shift"] = centroid.tolist()
    else:
        meta["centroid_shift"] = [0.0, 0.0, 0.0]

    # Downsample early (critical for 8GB RAM)
    pcd = pcd.voxel_down_sample(cfg.voxel_size)
    meta["downsampled_points"] = int(len(pcd.points))

    # Optional outlier removal (off by default for speed)
    if cfg.remove_statistical_outliers:
        pcd, ind = pcd.remove_statistical_outlier(
            nb_neighbors=cfg.nb_neighbors,
            std_ratio=cfg.std_ratio,
        )
        meta["outlier_removed_points"] = int(len(pcd.points))
        meta["outlier_kept_ratio"] = float(len(ind) / max(1, meta["downsampled_points"]))

    # Hard cap to prevent blow-ups on huge scans
    pcd = _cap_points(pcd, cfg.max_points)
    meta["capped_points"] = int(len(pcd.points))

    # Normals (needed for point-to-plane ICP + GICP quality)
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=cfg.normal_radius, max_nn=cfg.normal_max_nn)
    )
    pcd.normalize_normals()

    meta["has_normals"] = True
    meta["normal_radius"] = cfg.normal_radius
    meta["normal_max_nn"] = cfg.normal_max_nn

    return pcd, meta


def load_or_build_cache(
    src_path: Path,
    cache_dir: Path,
    cfg: PreprocessConfig,
    cache_format: str = "ply",
) -> Tuple[o3d.geometry.PointCloud, Dict[str, Any], Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)

    key = _cache_key(src_path, cfg)
    cached_pcd_path = cache_dir / f"{src_path.stem}_{key}.{cache_format}"
    cached_meta_path = cache_dir / f"{src_path.stem}_{key}.json"

    if cached_pcd_path.exists() and cached_meta_path.exists():
        pcd = o3d.io.read_point_cloud(str(cached_pcd_path))
        meta = json.loads(cached_meta_path.read_text())
        meta["cache_hit"] = True
        return pcd, meta, cached_pcd_path

    pcd, meta = preprocess_point_cloud(src_path, cfg)
    meta["cache_hit"] = False

    ok = o3d.io.write_point_cloud(str(cached_pcd_path), pcd, write_ascii=False, compressed=True)
    if not ok:
        raise RuntimeError(f"Failed to write cache point cloud: {cached_pcd_path}")

    cached_meta_path.write_text(json.dumps(meta, indent=2))
    return pcd, meta, cached_pcd_path

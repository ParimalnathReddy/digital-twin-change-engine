from __future__ import annotations
import numpy as np
import open3d as o3d


def compute_nn_distance(
    source_aligned: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
):
    """
    For each point in source_aligned, compute distance to nearest point in target.
    Returns distances (N,) and indices (N,)
    """
    tgt_tree = o3d.geometry.KDTreeFlann(target)
    src_pts = np.asarray(source_aligned.points)

    distances = np.zeros(len(src_pts), dtype=np.float32)
    indices = np.zeros(len(src_pts), dtype=np.int32)

    for i, p in enumerate(src_pts):
        _, idx, d2 = tgt_tree.search_knn_vector_3d(p, 1)
        indices[i] = idx[0]
        distances[i] = np.sqrt(d2[0])

    return distances, indices

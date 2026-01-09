from __future__ import annotations
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt


def colorize_by_distance(pcd, distances, vmax=None):
    d = distances.copy()
    if vmax is None:
        vmax = np.percentile(d, 95)

    d = np.clip(d / vmax, 0, 1)

    colors = plt.get_cmap("inferno")(d)[:, :3]
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def save_overlay_image(src, tgt, out_path):
    src.paint_uniform_color([1, 0, 0])
    tgt.paint_uniform_color([0, 1, 0])

    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False)
    vis.add_geometry(src)
    vis.add_geometry(tgt)
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(str(out_path))
    vis.destroy_window()


def save_heatmap_image(pcd, out_path):
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False)
    vis.add_geometry(pcd)
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(str(out_path))
    vis.destroy_window()

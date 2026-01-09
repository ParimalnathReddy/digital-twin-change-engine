from pathlib import Path
import json
import sys
import numpy as np
import open3d as o3d

# Allow running this script directly without installing the package.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dtce.io.preprocess import PreprocessConfig, load_or_build_cache
from dtce.change.nn_distance import compute_nn_distance
from dtce.change.stats import summarize_distances, export_csv
from dtce.viz.render import colorize_by_distance, save_overlay_image, save_heatmap_image


def main():
    out_dir = Path("outputs/run_change_001")
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Inputs
    t0 = Path("data/extract/LivingRoomPointClouds/cloud_bin_1.ply")
    t1 = Path("data/extract/LivingRoomPointClouds/cloud_bin_2.ply")
    T_path = Path("outputs/run_reg_001/T_t1_to_t0.json")

    # --- Load transform
    T = np.array(json.loads(T_path.read_text())["T"])

    # --- Load cached clouds
    cfg = PreprocessConfig()
    cache_dir = Path("data/cache")

    tgt, _, _ = load_or_build_cache(t0, cache_dir, cfg)
    src, _, _ = load_or_build_cache(t1, cache_dir, cfg)

    # --- Align source
    src_aligned = o3d.geometry.PointCloud(src)
    src_aligned.transform(T)

    # --- Compute NN distances
    print("Computing nearest-neighbor distances...")
    distances, _ = compute_nn_distance(src_aligned, tgt)

    # --- Stats
    stats = summarize_distances(distances, threshold=0.03)
    print("Change stats:", stats)

    (out_dir / "change_summary.json").write_text(json.dumps(stats, indent=2))
    export_csv(distances, out_dir / "change_distances.csv")

    # --- Heatmap coloring
    heatmap = colorize_by_distance(o3d.geometry.PointCloud(src_aligned), distances)
    o3d.io.write_point_cloud(str(out_dir / "change_heatmap.ply"), heatmap)

    # --- Visual exports
    print("Saving overlay image...")
    save_overlay_image(
        o3d.geometry.PointCloud(src_aligned),
        o3d.geometry.PointCloud(tgt),
        out_dir / "aligned_overlay.png",
    )

    print("Saving heatmap image...")
    save_heatmap_image(heatmap, out_dir / "change_heatmap.png")

    print("Outputs written to:", out_dir.resolve())


if __name__ == "__main__":
    main()

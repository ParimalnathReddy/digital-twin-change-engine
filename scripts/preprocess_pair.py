from pathlib import Path
import sys
import yaml

# Allow running this script directly without installing the package.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dtce.io.preprocess import PreprocessConfig, load_or_build_cache, detect_planes
import open3d as o3d

def main():
    cfg_path = Path("configs/default.yaml")
    cfg = yaml.safe_load(cfg_path.read_text())

    pp = cfg["preprocess"]
    cache_cfg = cfg.get("cache", {})
    preprocess_cfg = PreprocessConfig(**pp)

    #  Set these once you locate actual files
    t0 = Path(r"/Users/parimal/Desktop/PYTHON/PYTHONPRACTICE/PROJECTS/digital-twin-change-engine/data/extract/LivingRoomPointClouds/cloud_bin_1.ply")
    t1 = Path(r"/Users/parimal/Desktop/PYTHON/PYTHONPRACTICE/PROJECTS/digital-twin-change-engine/data/extract/LivingRoomPointClouds/cloud_bin_2.ply")

    cache_dir = Path(r"/Users/parimal/Desktop/PYTHON/PYTHONPRACTICE/PROJECTS/digital-twin-change-engine/data/cache")

    pcd0, meta0, p0 = load_or_build_cache(t0, cache_dir, preprocess_cfg, cache_cfg.get("format", "ply"))
    pcd1, meta1, p1 = load_or_build_cache(t1, cache_dir, preprocess_cfg, cache_cfg.get("format", "ply"))

    print("\n=== T0 ===")
    print("cache:", p0)
    print(meta0)

    print("\n=== T1 ===")
    print("cache:", p1)
    print(meta1)
    
    # Plane Segmentation & Visualization
    seg = cfg.get("registration", {}).get("segmentation", {})
    if seg.get("enable", False):
        print("\n=== Plane Segmentation ===")
        # Detect plane on T0
        plane_model, inliers = detect_planes(
            pcd0,
            distance_threshold=seg.get("distance_threshold", 0.02),
            ransac_n=seg.get("ransac_n", 3),
            num_iterations=seg.get("num_iterations", 1000),
        )
        [a, b, c, d] = plane_model
        print(f"Plane model: {a:.2f}x + {b:.2f}y + {c:.2f}z + {d:.2f} = 0")
        
        if seg.get("visualize", False):
            print("Visualizing plane fitting... (Close window to continue)")
            inlier_cloud = pcd0.select_by_index(inliers)
            inlier_cloud.paint_uniform_color([1.0, 0, 0]) # Red plane
            outlier_cloud = pcd0.select_by_index(inliers, invert=True)
            outlier_cloud.paint_uniform_color([0.8, 0.8, 0.8]) # Grey outliers
            
            o3d.visualization.draw_geometries([inlier_cloud, outlier_cloud], window_name="RANSAC Plane Fitting")

if __name__ == "__main__":
    main()

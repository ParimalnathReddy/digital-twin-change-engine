from pathlib import Path
import json
import time
import yaml

import open3d as o3d

from dtce.io.preprocess import PreprocessConfig, load_or_build_cache
from dtce.registration.global_ransac import RansacConfig, global_register_ransac
from dtce.registration.refine_gicp import GICPConfig, refine_gicp
from dtce.registration.validate import SuccessCriteria, evaluate_alignment, is_success


def main():
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text())

    # --- Paths: use your real inputs (these worked in Module 1)
    t0 = Path("data/extract/LivingRoomPointClouds/cloud_bin_1.ply")
    t1 = Path("data/extract/LivingRoomPointClouds/cloud_bin_4.ply")

    out_dir = Path("outputs/run_reg_001")
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Configs
    pp_cfg = PreprocessConfig(**cfg["preprocess"])
    r_cfg = RansacConfig(**cfg["registration"]["ransac"])
    g_cfg = GICPConfig(**cfg["registration"]["gicp"])
    crit = SuccessCriteria(**cfg["registration"]["success"])
    voxels = cfg["registration"]["fallback_voxels"]

    cache_dir = Path("data/cache")
    cache_format = cfg.get("cache", {}).get("format", "ply")

    # --- Load cached (or build)
    src, src_meta, src_cache = load_or_build_cache(t1, cache_dir, pp_cfg, cache_format)  # source = T1
    tgt, tgt_meta, tgt_cache = load_or_build_cache(t0, cache_dir, pp_cfg, cache_format)  # target = T0

    run_summary = {
        "t0": str(t0),
        "t1": str(t1),
        "source_cache": str(src_cache),
        "target_cache": str(tgt_cache),
        "trials": [],
        "chosen": None,
    }

    best = None

    for voxel in voxels:
        t_start = time.time()

        # 1) Global init
        T0, meta_r = global_register_ransac(src, tgt, voxel, r_cfg)

        # 2) Refine with GICP
        T1, meta_g = refine_gicp(src, tgt, T0, voxel, g_cfg)

        # 3) Evaluate
        max_corr = voxel * cfg["registration"]["gicp"]["max_corr_multiplier"]
        metrics = evaluate_alignment(src, tgt, T1, max_corr)
        ok, reason = is_success(metrics, crit)

        trial = {
            "voxel": voxel,
            "ransac": meta_r,
            "gicp": meta_g,
            "eval": metrics,
            "ok": ok,
            "reason": reason,
            "runtime_sec": round(time.time() - t_start, 3),
            "T": T1.tolist(),
        }
        run_summary["trials"].append(trial)

        print(f"\n=== Trial voxel={voxel} ===")
        print("RANSAC:", {k: meta_r[k] for k in ["fitness", "rmse", "correspondence_set_size"]})
        print("GICP  :", {k: meta_g[k] for k in ["fitness", "rmse"]})
        print("EVAL  :", metrics, "->", ("SUCCESS" if ok else f"FAIL ({reason})"))

        if ok and (best is None or metrics["rmse"] < best["eval"]["rmse"]):
            best = trial

    if best is None:
        print("\n❌ No successful registration according to criteria.")
        print("Tip: relax criteria in configs/default.yaml or try different pair (bin_1 vs bin_5).")
        run_summary["chosen"] = None
    else:
        print("\n✅ Chosen best trial:", {"voxel": best["voxel"], **best["eval"]})
        run_summary["chosen"] = {"voxel": best["voxel"], **best["eval"]}

        # Save transform
        (out_dir / "T_t1_to_t0.json").write_text(json.dumps({"T": best["T"]}, indent=2))

        # Save full summary
    (out_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2))
    print("Saved:", out_dir / "run_summary.json")
    if best:
        print("Saved:", out_dir / "T_t1_to_t0.json")

    # Optional quick visual check (press q to close)
    # NOTE: Comment out if running headless
    if best:
        src_vis = o3d.io.read_point_cloud(str(src_cache))
        tgt_vis = o3d.io.read_point_cloud(str(tgt_cache))
        src_vis.transform(o3d.utility.Matrix4dVector([best["T"]])[0])  # apply transform
        src_vis.paint_uniform_color([1, 0, 0])  # red
        tgt_vis.paint_uniform_color([0, 1, 0])  # green
        o3d.visualization.draw_geometries([src_vis, tgt_vis])


if __name__ == "__main__":
    main()

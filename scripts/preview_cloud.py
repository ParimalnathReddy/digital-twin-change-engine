import open3d as o3d
from pathlib import Path

pcd_path = Path(
    "/Users/parimal/Desktop/PYTHON/PYTHONPRACTICE/PROJECTS/digital-twin-change-engine/data/extract/LivingRoomPointClouds/cloud_bin_2.ply"
)

pcd = o3d.io.read_point_cloud(str(pcd_path))

print("File:", pcd_path.name)
print("Points:", len(pcd.points))

o3d.visualization.draw_geometries(
    [pcd],
    window_name="Living Room Point Cloud",
    width=1024,
    height=768
)

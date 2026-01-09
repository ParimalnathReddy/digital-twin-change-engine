import open3d as o3d
from pathlib import Path

def get_dataset(data_root=None):
    # Works across Open3D versions
    if hasattr(o3d.data, "RedwoodLivingRoomPointClouds"):
        cls = o3d.data.RedwoodLivingRoomPointClouds
    elif hasattr(o3d.data, "LivingRoomPointClouds"):
        cls = o3d.data.LivingRoomPointClouds
    else:
        raise RuntimeError("No Living Room dataset found in this Open3D build.")

    if data_root is None:
        return cls()

    try:
        return cls(data_root=str(data_root))
    except TypeError:
        return cls()

print("Downloading Living Room point clouds via Open3D dataset API...")
# Path to save the dataset (used when supported by the Open3D version)
data_root = Path("/Users/parimal/Desktop/PYTHON/PYTHONPRACTICE/PROJECTS/digital-twin-change-engine/data")

# Open3D downloads on init; some versions accept data_root to customize location.
ds = get_dataset(data_root=data_root)

plys = []
if hasattr(ds, "paths"):
    plys = [Path(p) for p in ds.paths if str(p).endswith(".ply")]

if not plys:
    root = Path(ds.data_root)
    plys = sorted(root.rglob("*.ply"))

print(f"Downloaded {len(plys)} point clouds")
print("First 5:", [p.name for p in plys[:5]])
if plys:
    print("Example pair:", plys[0].name, plys[min(30, len(plys)-1)].name)
else:
    print("No .ply files found; check dataset download/extract.")
print("Data root:", ds.data_root)

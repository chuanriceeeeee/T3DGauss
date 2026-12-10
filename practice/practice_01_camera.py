from pathlib import Path
import numpy as np
import torch

# load camera matrices
import json
root = Path(__file__).resolve().parents[1]
path = root / "data/still_life_256_v1/frames/c000_l000.npz"

with np.load(path) as frame:
    position_np = frame["position_ws"]
    valid_np = frame["valid_surface"]
    depth_np = frame["depth_z"]

position_worldspace = torch.as_tensor(position_np, dtype=torch.float64)
valid_surface = torch.as_tensor(valid_np, dtype=torch.float64)
depth_z = torch.as_tensor(depth_np, dtype=torch.float64)

print("position_worldspace:", position_worldspace.shape, position_worldspace.dtype, position_worldspace.device)

valid_map = valid_surface[:, :, 0]
mask = valid_map > 0.5
print("mask:", mask.shape, mask.dtype, mask.device)

if mask.shape != position_worldspace.shape[:2]:
    raise ValueError("mask shape does not match the position image")

points_worldspace = position_worldspace[mask]

print("points_worldspace:", points_worldspace.shape, points_worldspace.dtype, points_worldspace.device)

rows, cols = torch.where(mask)
print("rows shape :", rows.shape, rows.dtype, rows[:5])
print("cols shape :", cols.shape, cols.dtype, cols[:5])

u = cols.to(torch.float64) + 0.5
v = rows.to(torch.float64) + 0.5

pixels_target = torch.stack([u,v], dim = 1)
print("pixels_target.shape:", pixels_target.shape)
print("pixels_target.dtype:", pixels_target.dtype)
print("pixels_target[0]:", pixels_target[0], pixels_target[0].dtype)


# load camera matrices
# c2w_blender
manifest_path = root / "data/still_life_256_v1/manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

camera = manifest["cameras"]["c000"]
c2w_blender = torch.as_tensor(camera["camera_to_world_blender"],
    dtype=torch.float64,)
print("c2w_blender.shape:", c2w_blender.shape)
print("c2w_blender.dtype:", c2w_blender.dtype)

# flip matrix: Y Z
axis_flip = torch.diag(
    torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64)
)

print("axis_flip shape:", axis_flip.shape)
c2w_cv = c2w_blender @ axis_flip
print("c2w_cv shape:", c2w_cv.shape)
w2c_cv = torch.linalg.inv(c2w_cv)

ones =  torch.ones((points_worldspace.shape[0], 1), dtype = points_worldspace.dtype)
points_worldspace_h = torch.cat([points_worldspace, ones], dim = 1)

# coordinate 
points_cv_h = points_worldspace_h @ w2c_cv.T

points_cv = points_cv_h[:, :3]

print("points_worldspace_h:", points_worldspace_h.shape)
print("points_cv:", points_cv.shape)
print("minimum camera Z:", points_cv[:, 2].min().item())

depth_reference = depth_z[mask]
depth_error = (points_cv[:, 2:3] - depth_reference).abs()

# !: depth_error.max().item()
print("maximum depth error:", depth_error.max().item())


# camera location to pixel location
"""load matrix K"""
K = torch.as_tensor(camera["K"], dtype=torch.float64)
print("K:", K.shape)

projection = points_cv@K.T
pixels_pred = projection[:,:2]/projection[:,2:3]

# oujilide caculate
pixel_delta = pixels_pred - pixels_target
pixel_error = torch.linalg.vector_norm(pixel_delta, dim=1)

print("projection:", projection.shape)
print("pixels_pred:", pixels_pred.shape)
print("pixel_error:", pixel_error.shape)
print("first prediction:", pixels_pred[0])
print("first target:", pixels_target[0])
print("median pixel error:", pixel_error.median().item())
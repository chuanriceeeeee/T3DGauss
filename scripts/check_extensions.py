"""Small real CUDA calls; no dataset download or paper-quality claim."""
from pathlib import Path
import importlib.util
import sys
import torch

root = Path(__file__).resolve().parents[1]
repo = root / 'external' / 'Relightable3DGaussian'
sys.path.insert(0, str(repo))
from simple_knn._C import distCUDA2

points = torch.tensor([[-.2, -.2, 2.], [.2, -.2, 2.],
                       [-.2, .2, 2.], [.2, .2, 2.]], device='cuda')
distances = distCUDA2(points)
assert torch.isfinite(distances).all() and (distances > 0).all()
print('KNN_CUDA_PASS', flush=True)

# Load the rasterizer wrapper without importing the whole training package.
spec = importlib.util.spec_from_file_location('raster_check', repo / 'gaussian_renderer/r3dg_rasterization.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from utils.graphics_utils import getProjectionMatrix
projection = getProjectionMatrix(.01, 100., 1., 1.).T.cuda()
settings = module.GaussianRasterizationSettings(
    image_height=32, image_width=32, tanfovx=0.54630249, tanfovy=0.54630249,
    cx=16., cy=16., bg=torch.zeros(3, device='cuda'), scale_modifier=1.,
    viewmatrix=torch.eye(4, device='cuda'), projmatrix=projection,
    sh_degree=0, campos=torch.zeros(3, device='cuda'), prefiltered=False,
    backward_geometry=True, computer_pseudo_normal=False, debug=False)
positions = points.clone().requires_grad_()
colors = torch.full((4, 3), .5, device='cuda', requires_grad=True)
features = torch.ones((4, 3), device='cuda', requires_grad=True)
rotations = torch.tensor([[1., 0., 0., 0.]] * 4, device='cuda')
scales = torch.full((4, 3), .1, device='cuda')
out = module.GaussianRasterizer(settings)(
    means3D=positions, means2D=torch.zeros_like(positions, requires_grad=True),
    opacities=torch.full((4, 1), .8, device='cuda'), colors_precomp=colors,
    scales=scales, rotations=rotations, features=features)
image = out[2]
assert torch.isfinite(image).all() and image.sum() > 0
loss = image.square().mean() + out[5].square().mean()
loss.backward()
assert colors.grad is not None and torch.isfinite(colors.grad).all() and colors.grad.abs().sum() > 0
assert positions.grad is not None and torch.isfinite(positions.grad).all()
assert features.grad is not None and torch.isfinite(features.grad).all()
torch.cuda.synchronize()
print('GAUSSIAN_FORWARD_BACKWARD_PASS', flush=True)

from bvh import RayTracer
tracer = RayTracer(points, scales, rotations)
assert tracer.tree.is_cuda
inverse_covariance = torch.tensor([[100., 0., 0., 100., 0., 100.]] * 4, device='cuda')
directions = torch.nn.functional.normalize(points, dim=-1)[:, None, :].contiguous()
origins = torch.zeros_like(directions)
visibility = tracer.trace_visibility(
    origins, directions, points, inverse_covariance,
    torch.full((4, 1), .8, device='cuda'),
    torch.tensor([[0., 0., -1.]] * 4, device='cuda'))['visibility']
assert torch.isfinite(visibility).all() and (visibility >= 0).all() and (visibility <= 1).all()
print('BVH_BUILD_TRACE_PASS', flush=True)

import nvdiffrast.torch as dr
texture = torch.rand(1, 4, 4, 3, device='cuda', requires_grad=True)
uv = torch.full((1, 2, 2, 2), .5, device='cuda', requires_grad=True)
sample = dr.texture(texture, uv, filter_mode='linear')
sample.sum().backward()
assert texture.grad is not None and torch.isfinite(texture.grad).all()
torch.cuda.synchronize()
print('NVDIFFRAST_TEXTURE_BACKWARD_PASS', flush=True)

"""200-step fixed-geometry Gaussian color fit, not a material benchmark."""
from pathlib import Path
import importlib.util
import json
import sys
import torch

root = Path(__file__).resolve().parents[1]
repo = root / 'external/Relightable3DGaussian'
sys.path.insert(0, str(repo))
spec = importlib.util.spec_from_file_location('raster_training_check', repo / 'gaussian_renderer/r3dg_rasterization.py')
raster = importlib.util.module_from_spec(spec)
spec.loader.exec_module(raster)
from utils.graphics_utils import getProjectionMatrix

torch.manual_seed(42)
points = torch.tensor([[-.2, -.2, 2.], [.2, -.2, 2.],
                       [-.2, .2, 2.], [.2, .2, 2.]], device='cuda')
rotations = torch.tensor([[1., 0., 0., 0.]] * 4, device='cuda')
settings = raster.GaussianRasterizationSettings(
    image_height=32, image_width=32, tanfovx=.54630249, tanfovy=.54630249,
    cx=16., cy=16., bg=torch.zeros(3, device='cuda'), scale_modifier=1.,
    viewmatrix=torch.eye(4, device='cuda'),
    projmatrix=getProjectionMatrix(.01, 100., 1., 1.).T.cuda(),
    sh_degree=0, campos=torch.zeros(3, device='cuda'), prefiltered=False,
    backward_geometry=False, computer_pseudo_normal=False, debug=False)
renderer = raster.GaussianRasterizer(settings)

def render(colors):
    return renderer(
        means3D=points, means2D=torch.zeros_like(points),
        opacities=torch.full((4, 1), .8, device='cuda'), colors_precomp=colors,
        scales=torch.full((4, 3), .1, device='cuda'), rotations=rotations)[2]

with torch.no_grad():
    target = render(torch.full((4, 3), .7, device='cuda'))
raw = torch.nn.Parameter(torch.zeros((4, 3), device='cuda'))
optimizer = torch.optim.Adam([raw], lr=.05)
initial = (render(raw.sigmoid()) - target).square().mean().item()
for _ in range(200):
    optimizer.zero_grad(set_to_none=True)
    loss = (render(raw.sigmoid()) - target).square().mean()
    loss.backward()
    assert torch.isfinite(raw.grad).all()
    optimizer.step()
with torch.no_grad():
    prediction = render(raw.sigmoid())
    final = (prediction - target).square().mean().item()
assert final < initial * .01
folder = root / 'outputs/environment'
folder.mkdir(parents=True, exist_ok=True)
checkpoint = folder / 'smoke_checkpoint.pt'
torch.save({'raw_color': raw.detach().cpu(), 'steps': 200}, checkpoint)
loaded = torch.load(checkpoint, weights_only=True)
with torch.no_grad():
    restored = render(loaded['raw_color'].cuda().sigmoid())
torch.testing.assert_close(restored, prediction)
result = {'steps': 200, 'initial_mse': initial, 'final_mse': final,
          'gaussian_optimization': 'PASS', 'save_reload': 'PASS',
          'scope': 'synthetic same-renderer color fit; not BRDF recovery or paper reproduction'}
(folder / 'training-check.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2))

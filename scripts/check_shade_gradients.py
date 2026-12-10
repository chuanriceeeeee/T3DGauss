"""使用中心有限差分验证着色器对 Albedo 与 Roughness 的解析梯度。"""

from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t3dgs.backend import shade


def main():
    options = {'dtype': torch.float64, 'device': 'cuda'}
    geometry = {
        'xyz': torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.1]], **options),
        'normal_ws': torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.2, 1.0]], **options),
    }
    camera = SimpleNamespace(camera_center=torch.tensor([0.2, 0.3, 2.0], **options))
    light = {'direction_ws': [0.0, 0.6, 0.8], 'radiance': [1.0, 0.8, 1.3]}

    albedo = torch.tensor(
        [[0.45, 0.2, 0.08], [0.12, 0.3, 0.7]],
        requires_grad=True,
        **options,
    )
    roughness = torch.tensor([[0.25], [0.65]], requires_grad=True, **options)

    def shade_fn(albedo_in, roughness_in):
        return shade(geometry, albedo_in, roughness_in, camera, light)

    torch.autograd.gradcheck(
        shade_fn,
        (albedo, roughness),
        eps=1e-6,
        atol=1e-7,
        rtol=1e-4,
    )
    print('SHADE_GRADCHECK_PASS (albedo and roughness, eps=1e-6, atol=1e-7, rtol=1e-4)')


if __name__ == '__main__':
    main()

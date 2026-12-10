"""使用当前着色器进行受控材质反演验证（已知半球几何与光照，无 3DGS 重建）。"""

import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t3dgs.backend import shade


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--target-roughness', type=float, default=0.35)
    parser.add_argument('--output', type=Path, default=Path('outputs/learn_materials'))
    args = parser.parse_args()
    if args.steps < 1 or not np.isfinite(args.lr) or args.lr <= 0 or not 0.04 < args.target_roughness < 1:
        parser.error('steps/lr must be positive; target roughness must be in (0.04, 1)')
    return args


def build_hemisphere_geometry(device):
    """构造解析上半球表面点云与法线，用于隔离几何误差。"""
    grid = torch.linspace(-0.95, 0.95, 32, device=device)
    yy, xx = torch.meshgrid(grid.flip(0), grid, indexing='ij')
    valid = xx.square() + yy.square() < 0.95 ** 2
    xy = torch.stack([xx[valid], yy[valid]], dim=-1)
    z = (1.0 - xy.square().sum(dim=-1, keepdim=True)).sqrt()
    normals = torch.cat([xy, z], dim=-1)
    geometry = {'xyz': normals * 0.6, 'normal_ws': normals}
    return geometry, valid


def render_under_lights(geometry, albedo, roughness, camera, lights):
    """在多盏方向光下渲染同一组共享材质。"""
    point_count = len(geometry['normal_ws'])
    albedo_per_point = albedo.expand(point_count, 3)
    roughness_per_point = roughness.expand(point_count, 1)

    outputs = []
    for light in lights:
        rgb = shade(geometry, albedo_per_point, roughness_per_point, camera, light)
        outputs.append(rgb)
    return torch.stack(outputs)


def save_comparison_image(target, initial, final, valid_mask, output_path, device):
    """生成 3x3 对比图（行：训练光0/训练光1/留出光；列：真值/初始/学习结果）。"""
    rows = []
    for light_index in range(len(target)):
        tiles = []
        for values in (target, initial, final):
            tile = torch.zeros(32, 32, 3, device=device)
            tile[valid_mask] = values[light_index]
            tiles.append(tile)
        rows.append(torch.cat(tiles, dim=1))

    linear = torch.cat(rows, dim=0).clamp_min(0).cpu().numpy()
    srgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * (linear ** (1.0 / 2.4)) - 0.055,
    )
    image = Image.fromarray((srgb.clip(0.0, 1.0) * 255).astype(np.uint8))
    image.resize((576, 576), Image.Resampling.NEAREST).save(output_path)


def main():
    args = parse_args()
    torch.manual_seed(42)
    device = torch.device('cuda')

    geometry, valid_mask = build_hemisphere_geometry(device)
    camera = SimpleNamespace(camera_center=torch.tensor([0.0, 0.0, 3.0], device=device))

    raw_directions = [[0.0, 0.0, 1.0], [0.6, 0.2, 1.0], [-0.5, 0.4, 1.0]]
    lights = []
    for direction in raw_directions:
        unit_dir = F.normalize(torch.tensor(direction), dim=0).tolist()
        lights.append({'direction_ws': unit_dir, 'radiance': [2.0, 2.0, 2.0]})

    target_albedo = torch.tensor([0.45, 0.20, 0.08], device=device)
    target_roughness = torch.tensor([args.target_roughness], device=device)
    with torch.no_grad():
        target = render_under_lights(geometry, target_albedo, target_roughness, camera, lights)

    # 待优化的 4 个无约束叶节点参数（3 通道 Albedo + 1 通道 Roughness）
    raw_albedo = torch.nn.Parameter(torch.zeros(3, device=device))
    raw_roughness = torch.nn.Parameter(torch.tensor([0.6], device=device))
    optimizer = torch.optim.Adam([raw_albedo, raw_roughness], lr=args.lr)

    def decode_material():
        albedo = raw_albedo.sigmoid()
        roughness = 0.04 + 0.96 * raw_roughness.sigmoid()
        return albedo, roughness

    with torch.no_grad():
        init_albedo, init_roughness = decode_material()
        initial = render_under_lights(geometry, init_albedo, init_roughness, camera, lights).clone()

    history = []
    first_gradient = None
    for step in range(args.steps):
        albedo, roughness = decode_material()
        prediction = render_under_lights(geometry, albedo, roughness, camera, lights)

        # 仅使用前两盏光计算训练损失，第三盏光作为留出光照测试集
        loss = (prediction[:2] - target[:2]).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        grads_finite = all(
            param.grad is not None and torch.isfinite(param.grad).all()
            for param in (raw_albedo, raw_roughness)
        )
        if not torch.isfinite(loss) or not grads_finite:
            raise RuntimeError('Non-finite loss or missing/non-finite material gradient')

        if step == 0:
            first_gradient = {
                'raw_albedo': raw_albedo.grad.detach().cpu().tolist(),
                'raw_roughness': raw_roughness.grad.detach().cpu().tolist(),
            }

        history.append([step, loss.item(), *albedo.detach().cpu().tolist(), roughness.item()])
        optimizer.step()

    with torch.no_grad():
        albedo, roughness = decode_material()
        final = render_under_lights(geometry, albedo, roughness, camera, lights)
        train_l1 = (final[:2] - target[:2]).abs().mean().item()
        held_out_l1 = (final[2] - target[2]).abs().mean().item()

    report = {
        'scope': 'same_shader_shared_material_known_geometry_no_gaussian_reconstruction',
        'shader': 't3dgs.backend.shade',
        'seed': 42,
        'device': torch.cuda.get_device_name(),
        'steps': args.steps,
        'lr': args.lr,
        'loss': 'mean_linear_RGB_L1_on_two_training_lights',
        'target': {
            'albedo': target_albedo.cpu().tolist(),
            'roughness': target_roughness.item(),
        },
        'learned': {
            'albedo': albedo.cpu().tolist(),
            'roughness': roughness.item(),
        },
        'first_raw_gradient': first_gradient,
        'initial_train_l1': history[0][1],
        'final_train_l1': train_l1,
        'held_out_light_l1': held_out_l1,
        'lights': lights,
        'held_out_light_index': 2,
        'albedo_max_error': (albedo - target_albedo).abs().max().item(),
        'roughness_error': (roughness - target_roughness).abs().item(),
        'preview': (
            'rows: train light 0, train light 1, held-out light; '
            'columns: target, initial, learned; linear_to_sRGB'
        ),
    }

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (args.output / 'history.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['step', 'train_l1', 'albedo_r', 'albedo_g', 'albedo_b', 'roughness'])
        writer.writerows(history)
    save_comparison_image(
        target, initial, final, valid_mask, args.output / 'comparison.png', device
    )
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

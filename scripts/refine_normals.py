"""仅用训练视角的渲染深度和训练 RGB 精修法线，另存可交给 materials 的几何。"""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pipeline import build_metadata, load_train_cache, sample_frame, to_numpy_cpu
from t3dgs.asset import load_asset
from t3dgs.backend import camera_from_record, masked_l1, pbr_render, tensor
from t3dgs.data import Dataset, digest, write_json


@torch.no_grad()
def depth_normals(output, record):
    """用相机 Z 深度反投影，在世界坐标系下对相邻表面点做中心差分。"""
    depth = output['depth_z'][0]
    rows, cols = torch.meshgrid(
        torch.arange(depth.shape[0], device=depth.device),
        torch.arange(depth.shape[1], device=depth.device),
        indexing='ij',
    )
    pixels = torch.stack((cols + 0.5, rows + 0.5, torch.ones_like(depth)), dim=-1)
    rays = pixels @ tensor(record['K']).inverse().T
    # 以相机中心为原点，平移不影响差分，旋转后仍可直接计算视线方向。
    rotation = tensor(record['camera_to_world_cv'])[:3, :3]
    points = (rays * depth[..., None]) @ rotation.T
    dx = points[1:-1, 2:] - points[1:-1, :-2]
    dy = points[2:, 1:-1] - points[:-2, 1:-1]
    normal = F.normalize(torch.linalg.cross(dy, dx), dim=-1)

    # 丢弃遮挡边界、低覆盖区域和掠射角，避免跨物体算差分。
    support = (output['alpha'] > 0.98).float()
    interior = -F.max_pool2d(-support, 3, stride=1)[0] > 0.5
    spread = F.max_pool2d(depth[None], 3, stride=1) + F.max_pool2d(-depth[None], 3, stride=1)
    cosine = -(normal * F.normalize(points[1:-1, 1:-1], dim=-1)).sum(-1)
    valid = interior & (spread[0] < 0.035) & (cosine > 0.35)
    if not valid.any():
        raise ValueError('No reliable depth normals')
    return normal[valid], valid


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='data/still_life_256_v1')
    parser.add_argument('--base', type=Path, default=Path('outputs/still_life_256_main_v3'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=400)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps 必须大于 0')
    if (args.run / 'geometry').exists():
        parser.error('几何目录已存在，请指定新的 --run')
    return args


def load_base(base, dataset):
    arrays, meta = load_asset(base / 'asset')
    source = base / 'geometry/geometry.npz'
    if meta['dataset_sha256'] != dataset.fingerprint or digest(source) != meta['geometry_sha256']:
        raise ValueError('Base asset provenance mismatch')
    with np.load(source) as package:
        geometry = {k: tensor(package[k]) for k in package.files}
        if any(not np.array_equal(package[k], arrays[k]) for k in package.files):
            raise ValueError('Base asset geometry mismatch')
    if meta.get('material_options', {}).get('visibility'):
        raise ValueError('法线精修需要使用无阴影基线资产')
    return geometry, tensor(arrays['albedo']), tensor(arrays['roughness']), meta


def refine_normals(dataset, geometry, albedo, roughness, steps):
    # 固定原始材质和高斯形状，优化器只更新法线。
    initial_normals = geometry['normal_ws']
    raw_normals = torch.nn.Parameter(initial_normals.clone())
    optimizer = torch.optim.Adam([raw_normals], lr=0.002)

    frames = dataset.frames('train')
    cache = load_train_cache(dataset, frames)
    records = dataset.manifest['cameras']
    camera_ids = sorted({frame['camera_id'] for frame in frames})
    cameras = {key: camera_from_record(records[key]) for key in camera_ids}
    normal_targets = {}
    history = []

    for step in range(steps):
        frame = sample_frame(step, frames)
        camera_id = frame['camera_id']
        target = cache[frame['id']]
        light = dataset.manifest['lights'][frame['light_id']]
        geometry['normal_ws'] = F.normalize(raw_normals, dim=-1)
        out = pbr_render(geometry, albedo, roughness, cameras[camera_id], light)

        # 同一机位的深度与灯光无关，伪法线只需计算一次。
        if camera_id not in normal_targets:
            normal_targets[camera_id] = depth_normals(out, records[camera_id])
        pseudo, valid = normal_targets[camera_id]
        predicted = out['features'][4:7, 1:-1, 1:-1].permute(1, 2, 0)[valid]
        normal_loss = 1.0 - F.cosine_similarity(predicted, pseudo).mean()
        anchor_loss = (geometry['normal_ws'] - initial_normals).square().sum(-1).mean()
        rgb_loss = masked_l1(out['rgb'], target['rgb'], target['mask'])
        loss = rgb_loss + 0.03 * normal_loss + 0.01 * anchor_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss) or raw_normals.grad is None or not torch.isfinite(raw_normals.grad).all():
            raise RuntimeError('Nonfinite normal refinement')
        optimizer.step()

        if step % 100 == 0 or step == steps - 1:
            entry = {
                'step': step + 1,
                'rgb': rgb_loss.item(),
                'normal': normal_loss.item(),
                'anchor': anchor_loss.item(),
            }
            history.append(entry)
            print(entry, flush=True)

    geometry['normal_ws'] = F.normalize(raw_normals.detach(), dim=-1)
    return history


def main():
    args = parse_args()
    dataset = Dataset(args.dataset)
    dataset.validate()
    geometry, albedo, roughness, meta = load_base(args.base, dataset)
    history = refine_normals(dataset, geometry, albedo, roughness, args.steps)

    folder = args.run / 'geometry'
    folder.mkdir(parents=True)
    np.savez_compressed(folder / 'geometry.npz', **to_numpy_cpu(geometry))
    write_json(folder / 'run.json', {
        **build_metadata(dataset),
        'stage': 'normal_refinement',
        'steps': meta['geometry_steps'],
        'geometry_init': meta['geometry_init'],
        'geometry_sha256': digest(folder / 'geometry.npz'),
        'base_geometry_sha256': meta['geometry_sha256'],
        'refine_steps': args.steps,
        'base_asset_sha256': meta['files']['gaussians.npz']['sha256'],
        'script_sha256': digest(__file__),
        'history': history,
        'truth_geometry_used': False,
    })


if __name__ == '__main__':
    main()

"""验证集逐像素重着色，交叉替换世界坐标和法线，固定真值材质与光照。"""

import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.check_forward_calibration import mean_metrics
from t3dgs.asset import load_asset
from t3dgs.backend import camera_from_record, rasterize, shade, tensor
from t3dgs.data import Dataset, digest, write_json


def compare_frame(frame, target, camera, light, maps, alpha):
    # 四组共用同一批内部像素，只替换着色器输入，不改变投影和覆盖范围。
    interior = tensor(target['valid_surface'])[..., 0] > 0.5
    valid = interior & (alpha > 0.95) & (maps[..., 3:].norm(dim=-1) > 1e-6)
    if not valid.any():
        raise ValueError(f"No shared pixels in {frame['id']}")

    positions, normals = maps[valid].split(3, dim=-1)
    true_positions = tensor(target['position_ws'])[valid]
    true_normals = tensor(target['normal_ws'])[valid]
    albedo = tensor(target['albedo'])[valid]
    roughness = tensor(target['roughness'])[valid]
    reference = tensor(target['rgb'])[valid]
    coverage = (valid.sum() / interior.sum()).item()
    cases = {
        'predicted': (positions, normals),
        'true_position': (true_positions, normals),
        'true_normal': (positions, true_normals),
        'both_true': (true_positions, true_normals),
    }
    row = {'frame_id': frame['id'], 'pixels': int(valid.sum())}
    for name, (xyz, normal_ws) in cases.items():
        geometry = {'xyz': xyz, 'normal_ws': normal_ws}
        rgb = shade(geometry, albedo, roughness, camera, light)
        error = rgb - reference
        mse = error.square().mean().clamp_min(1e-12)
        row[name] = {
            'rgb_mae': error.abs().mean().item(),
            'psnr_peak_1': (-10.0 * mse.log10()).item(),
            'coverage': coverage,
        }
    return row


@torch.no_grad()
def diagnose(dataset, asset):
    arrays, meta = load_asset(asset)
    if meta['dataset_sha256'] != dataset.fingerprint:
        raise ValueError('Asset/dataset mismatch')

    geometry = {k: tensor(v) for k, v in arrays.items() if k not in ('albedo', 'roughness')}
    colors = tensor(arrays['albedo'])
    features = torch.cat([geometry['xyz'], geometry['normal_ws']], dim=-1)
    methods = ('predicted', 'true_position', 'true_normal', 'both_true')
    cache = {}
    splits = {}

    for split in ('val_light', 'val_view', 'val_joint'):
        rows = []
        for frame in dataset.frames(split):
            camera_id = frame['camera_id']
            if camera_id not in cache:
                camera = camera_from_record(dataset.manifest['cameras'][camera_id])
                out = rasterize(geometry, camera, colors=colors, features=features)
                cache[camera_id] = camera, out['features'].permute(1, 2, 0), out['alpha'][0]
            camera, maps, alpha = cache[camera_id]
            light = dataset.manifest['lights'][frame['light_id']]
            target = dataset.load(frame)
            rows.append(compare_frame(frame, target, camera, light, maps, alpha))

        if rows:
            summary = {method: mean_metrics(rows, method) for method in methods}
            splits[split] = {'summary': summary, 'per_frame': rows}
            print(split, {name: round(stats['rgb_mae'], 7) for name, stats in summary.items()})

    return {
        'dataset_sha256': dataset.fingerprint,
        'asset_sha256': meta['files']['gaussians.npz']['sha256'],
        'script_sha256': digest(__file__),
        'protocol': (
            'Per-pixel shade after alpha-normalized XYZ/normal projection. Fixed GT material, '
            'V=1, same interior pixels with alpha>0.95 across methods. Mean over frames. '
            'Position only affects view direction. This does not measure silhouette or occlusion.'
        ),
        'splits': splits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='data/still_life_256_v1')
    parser.add_argument('--asset', default='outputs/still_life_256_main_v3/asset')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()

    dataset = Dataset(args.dataset)
    dataset.validate()
    write_json(args.output, diagnose(dataset, args.asset))


if __name__ == '__main__':
    main()

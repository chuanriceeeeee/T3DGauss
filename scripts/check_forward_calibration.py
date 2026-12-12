"""用合成真值拆分着色器、光强和物体遮挡造成的误差。"""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from t3dgs.asset import load_asset
from t3dgs.backend import camera_from_record, masked_l1, rasterize, shade, tensor, trace_lights
from t3dgs.data import Dataset, digest, write_json


def ray_hits_sphere(points, direction, radius):
    distance_along_ray = -(points @ direction)
    offset_squared = (points * points).sum(axis=1) - distance_along_ray ** 2
    half_chord = np.sqrt(np.maximum(radius ** 2 - offset_squared, 0))
    return (offset_squared < radius ** 2) & (distance_along_ray + half_chord > 1e-4)


def ray_hits_cylinder(points, direction, radius, depth):
    # 两个区间的交集同时覆盖圆柱侧壁和上下盖。
    radial_speed_squared = direction[:2] @ direction[:2]
    radial_offset = (points[:, :2] ** 2).sum(axis=1) - radius ** 2
    if radial_speed_squared > 1e-12:
        projected = points[:, :2] @ direction[:2]
        discriminant = projected ** 2 - radial_speed_squared * radial_offset
        root = np.sqrt(np.maximum(discriminant, 0))
        radial_near = (-projected - root) / radial_speed_squared
        radial_far = (-projected + root) / radial_speed_squared
        within_radius = discriminant >= 0
    else:
        radial_near, radial_far = -np.inf, np.inf
        within_radius = radial_offset <= 0

    half_height = depth / 2
    if abs(direction[2]) > 1e-12:
        cap_a = (-half_height - points[:, 2]) / direction[2]
        cap_b = (half_height - points[:, 2]) / direction[2]
        axial_near, axial_far = np.minimum(cap_a, cap_b), np.maximum(cap_a, cap_b)
        within_height = True
    else:
        axial_near, axial_far = -np.inf, np.inf
        within_height = np.abs(points[:, 2]) <= half_height

    entry = np.maximum(np.maximum(radial_near, axial_near), 1e-4)
    exit = np.minimum(radial_far, axial_far)
    return within_radius & within_height & (entry < exit)


def occluded_by_other_objects(positions, labels, direction, objects):
    blocked = np.zeros(len(positions), dtype=bool)
    for index, obj in enumerate(objects):
        relative = positions - obj['location']
        if obj['type'] == 'uv_sphere':
            hits = ray_hits_sphere(relative, direction, obj['radius'])
        elif obj['type'] == 'cylinder':
            hits = ray_hits_cylinder(relative, direction, obj['radius'], obj['depth'])
        else:
            raise ValueError(f"Unsupported diagnostic primitive: {obj['type']}")
        blocked |= (labels != index) & hits
    return blocked


def frame_diagnostic(dataset, frame, objects, colors):
    target = dataset.load(frame)
    camera_record = dataset.manifest['cameras'][frame['camera_id']]
    light = dataset.manifest['lights'][frame['light_id']]
    center = np.asarray(camera_record['camera_to_world_cv'], dtype=np.float32)[:3, 3]
    direction = np.asarray(light['direction_ws'], dtype=np.float32)
    direction /= np.linalg.norm(direction)
    view = center - target['position_ws']
    view /= np.maximum(np.linalg.norm(view, axis=-1, keepdims=True), 1e-8)
    color_distances = np.max(np.abs(target['albedo'][..., None, :] - colors), axis=-1)
    valid = (
        (target['valid_surface'][..., 0] > 0.5)
        & (color_distances.min(axis=-1) < 1e-4)
        & ((target['normal_ws'] @ direction) > 0.05)
        & ((target['normal_ws'] * view).sum(axis=-1) > 0.05)
    )

    positions = target['position_ws'][valid]
    normals = target['normal_ws'][valid]
    labels = color_distances[valid].argmin(axis=-1)
    geometry = {'xyz': tensor(positions), 'normal_ws': tensor(normals)}
    camera = SimpleNamespace(camera_center=tensor(center))
    with torch.no_grad():
        prediction = shade(
            geometry, tensor(target['albedo'][valid]), tensor(target['roughness'][valid]), camera, light,
        ).cpu().numpy()
    blocked = occluded_by_other_objects(positions, labels, direction, objects)
    return prediction, target['rgb'][valid], blocked


def measure(samples, gain):
    prediction = np.concatenate([sample[0] for sample in samples], axis=0)
    target = np.concatenate([sample[1] for sample in samples], axis=0)
    blocked = np.concatenate([sample[2] for sample in samples])
    shadowed = prediction * (~blocked[:, None])
    methods = {
        'direct': prediction,
        'gain_only': gain * prediction,
        'visibility_only': shadowed,
        'visibility_and_gain': gain * shadowed,
    }
    regions = {'all': np.ones(len(blocked), dtype=bool), 'exposed': ~blocked, 'occluded': blocked}
    result = {}
    for region, mask in regions.items():
        row = {'pixels': int(mask.sum())}
        for method, rgb in methods.items():
            row[method] = float(np.abs(rgb[mask] - target[mask]).mean()) if mask.any() else None
        row['mean_target_rgb'] = float(target[mask].mean()) if mask.any() else None
        row['mean_direct_rgb'] = float(prediction[mask].mean()) if mask.any() else None
        result[region] = row
    return result


def refit_with_visibility(dataset, geometry, cameras, visibility, steps):
    frames = dataset.frames('train')
    targets = {}
    for frame in frames:
        channels = dataset.load(frame)
        targets[frame['id']] = {
            key: tensor(channels[key]).permute(2, 0, 1) for key in ('rgb', 'mask')
        }
    raw_albedo = torch.nn.Parameter(torch.zeros_like(geometry['xyz']))
    raw_roughness = torch.nn.Parameter(torch.zeros_like(geometry['opacity']))
    optimizer = torch.optim.Adam([
        {'params': [raw_albedo], 'lr': 0.025},
        {'params': [raw_roughness], 'lr': 0.08},
    ])
    normals = torch.nn.functional.normalize(geometry['normal_ws'], dim=-1)
    with torch.enable_grad():
        for step in range(steps):
            frame = frames[int(np.random.default_rng(42 + step).integers(len(frames)))]
            light_id = frame['light_id']
            camera = cameras[frame['camera_id']]
            target = targets[frame['id']]
            albedo = raw_albedo.sigmoid()
            roughness = 0.05 + 0.95 * raw_roughness.sigmoid()
            colors = shade(geometry, albedo, roughness, camera, dataset.manifest['lights'][light_id])
            features = torch.cat((albedo, roughness, normals), dim=-1)
            output = rasterize(geometry, camera, colors=colors * visibility[light_id], features=features)
            loss = masked_l1(output['rgb'], target['rgb'], target['mask'])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss) or not all(
                parameter.grad is not None and torch.isfinite(parameter.grad).all()
                for parameter in (raw_albedo, raw_roughness)
            ):
                raise RuntimeError('Nonfinite visibility refit loss or gradient')
            optimizer.step()
            if (step + 1) % 800 == 0 or step + 1 == steps:
                print(f'BVH_REFIT step={step + 1} loss={loss.item():.7f}', flush=True)
    return raw_albedo.sigmoid(), 0.05 + 0.95 * raw_roughness.sigmoid()


@torch.no_grad()
def compare_frozen_asset(dataset, asset_dir, refit_steps, offset=0.05, opacity_floor=0.0):
    arrays, meta = load_asset(asset_dir)
    if meta['dataset_sha256'] != dataset.fingerprint:
        raise ValueError('Asset does not belong to the diagnostic dataset')
    geometry = {key: tensor(value) for key, value in arrays.items() if key not in ('albedo', 'roughness')}
    normals = geometry['normal_ws']
    albedo, roughness = tensor(arrays['albedo']), tensor(arrays['roughness'])
    lights = {
        key: light
        for key, light in dataset.manifest['lights'].items()
        if light['split'] == 'val' or (refit_steps and light['split'] == 'train')
    }
    visibility = trace_lights(geometry, lights, offset, opacity_floor)

    cameras = {name: camera_from_record(record) for name, record in dataset.manifest['cameras'].items()}
    material_normals = torch.nn.functional.normalize(normals, dim=-1)
    methods = {'direct': (albedo, roughness), 'bvh': (albedo, roughness)}
    if refit_steps:
        methods['bvh_refit'] = refit_with_visibility(dataset, geometry, cameras, visibility, refit_steps)

    splits = {}
    for split in ('val_light', 'val_joint'):
        rows = []
        for frame in dataset.frames(split):
            target = dataset.load(frame)
            mask = tensor(target['mask']).permute(2, 0, 1)
            rgb = tensor(target['rgb']).permute(2, 0, 1)
            camera = cameras[frame['camera_id']]
            light = dataset.manifest['lights'][frame['light_id']]
            transmission = visibility[frame['light_id']]
            row = {'frame_id': frame['id']}
            gt_valid = target['valid_surface'][..., 0] > 0.5
            for name, (a, r) in methods.items():
                colors = shade(geometry, a, r, camera, light)
                features = torch.cat((a, r, material_normals), dim=-1)
                rendered = rasterize(
                    geometry, camera, colors=colors if name == 'direct' else colors * transmission,
                    features=features,
                )
                error = rendered['rgb'] - rgb
                denominator = 3 * mask.sum() + 1e-8
                valid = gt_valid & (rendered['alpha'][0].cpu().numpy() > 0.95)
                predicted = rendered['features'].permute(1, 2, 0).cpu().numpy()
                row[name] = {
                    'rgb_mae': ((error.abs() * mask).sum() / denominator).item(),
                    'psnr_peak_1': (-10 * torch.log10((error.square() * mask).sum().div(denominator).clamp_min(1e-12))).item(),
                    'material_coverage': float(valid.sum() / max(1, gt_valid.sum())),
                    'albedo_mae': float(np.abs(predicted[..., :3][valid] - target['albedo'][valid]).mean()) if valid.any() else None,
                    'roughness_mae': float(np.abs(predicted[..., 3:4][valid] - target['roughness'][valid]).mean()) if valid.any() else None,
                }
            rows.append(row)
        if rows:
            splits[split] = {
                'frames': len(rows),
                'summary': {method: mean_metrics(rows, method) for method in methods},
                'per_frame': rows,
            }

    return {
        'asset_npz_sha256': meta['files']['gaussians.npz']['sha256'],
        'refit_steps': refit_steps,
        'offset': offset,
        'opacity_floor': opacity_floor,
        'protocol': (
            'Same frozen asset rendered with and without upstream Gaussian BVH visibility. '
            'Optional refit uses only training RGB and masks with frozen geometry and visibility. '
            'Validation uses the usual foreground RGB mask and alpha>0.95 for materials.'
        ),
        'lights': {
            name: {'mean_transmission': values.mean().item(), 'zero_fraction': (values == 0).float().mean().item()}
            for name, values in visibility.items()
        },
        'splits': splits,
    }


def mean_metrics(rows, method):
    summary = {}
    for key in rows[0][method]:
        values = [row[method][key] for row in rows if row[method][key] is not None]
        summary[key] = float(np.mean(values)) if values else None
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='data/still_life_256_v1')
    parser.add_argument('--output', required=True)
    parser.add_argument('--asset', help='另用冻结资产对比 Gaussian BVH 可见性')
    parser.add_argument('--refit-steps', type=int, default=0, help='以 BVH 可见性重新拟合材质的步数')
    parser.add_argument('--offset', type=float, default=0.05)
    parser.add_argument('--opacity-floor', type=float, default=0.0)
    args = parser.parse_args()
    if not np.isfinite(args.offset) or args.offset < 0 or not 0 <= args.opacity_floor <= 1:
        parser.error('Expected a nonnegative offset and opacity floor in [0, 1]')
    if args.refit_steps < 0 or (args.refit_steps and not args.asset):
        parser.error('--refit-steps must be nonnegative and requires --asset')

    dataset = Dataset(args.dataset)
    dataset.validate()
    objects = dataset.manifest['generator']['config']['objects']
    colors = np.asarray([obj['albedo'] for obj in objects], dtype=np.float32)
    splits = ('train', 'val_light', 'val_joint')
    samples = {
        split: [frame_diagnostic(dataset, frame, objects, colors) for frame in dataset.frames(split)]
        for split in splits
    }

    # 只用无遮挡的训练像素估计一个共享光强倍率，验证帧不参与拟合。
    numerator, denominator = 0.0, 0.0
    for prediction, target, blocked in samples['train']:
        exposed = ~blocked
        numerator += np.sum(prediction[exposed] * target[exposed], dtype=np.float64)
        denominator += np.sum(prediction[exposed] ** 2, dtype=np.float64)
    if denominator <= 0:
        raise ValueError('No illuminated training pixels for calibration')
    gain = float(numerator / denominator)
    report = {
        'dataset_sha256': dataset.fingerprint,
        'shader_sha256': digest(PROJECT_ROOT / 't3dgs/backend.py'),
        'protocol': (
            'Diagnostic only. Ground-truth AOV material, position, and normal. '
            'Interior pixels with NdotL and NdotV > 0.05. '
            'Other-object hard visibility uses analytic spheres and finite cylinders. '
            'Linear RGB MAE is pooled over pixels. Scalar gain is fitted on exposed training pixels.'
        ),
        'train_exposed_gain': gain,
        'splits': {
            split: {'frames': len(items), 'regions': measure(items, gain)}
            for split, items in samples.items() if items
        },
    }
    if args.asset:
        report['frozen_asset_visibility'] = compare_frozen_asset(
            dataset, args.asset, args.refit_steps, args.offset, args.opacity_floor,
        )
    write_json(args.output, report)
    print(f'FORWARD_DIAGNOSTIC_PASS {args.output} gain={gain:.4f}')


if __name__ == '__main__':
    main()

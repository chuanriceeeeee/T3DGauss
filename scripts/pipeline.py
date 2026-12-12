"""两阶段训练与评测入口：数据校验 -> 几何重建 -> 材质反演 -> 物理资产导出与评测。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from t3dgs.asset import load_asset, save_asset
from t3dgs.backend import (
    BasicPointCloud,
    GaussianModel,
    camera_from_record,
    first_order_edge_aware_loss,
    geometry_arrays,
    masked_l1,
    pbr_render,
    rasterize,
    ssim,
    tensor,
    trace_lights,
)
from t3dgs.data import Dataset, digest, write_json


def parse_args():
    parser = argparse.ArgumentParser(description='T3DGauss 两阶段训练与评测流水线')
    parser.add_argument('command', choices=['validate', 'geometry', 'materials', 'evaluate'])
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--run', default='outputs/pipeline_smoke')
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--points', type=int, default=1024)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smooth', type=float, default=0.0)
    parser.add_argument('--fix-roughness', type=float, default=None)
    parser.add_argument('--single-light', action='store_true')
    parser.add_argument('--bvh', action='store_true', help='使用已标定的固定几何方向光可见性')
    parser.add_argument('--interior-smooth', type=float, default=0.0)
    parser.add_argument('--knn-smooth', type=float, default=0.0, help='三维高斯邻域粗糙度平滑权重')
    parser.add_argument('--adaptive-knn', action='store_true', help='按前景亮度对粗糙度的敏感度调整邻域权重')
    parser.add_argument('--highlight-weight', type=float, default=0.0)
    parser.add_argument('--albedo-steps', type=int, default=0)
    parser.add_argument('--roughness-steps', type=int, default=0)
    args = parser.parse_args()

    if args.steps < 1 or args.points < 4:
        parser.error('steps>=1 and points>=4 required')
    if not np.isfinite(args.smooth) or args.smooth < 0:
        parser.error('--smooth must be finite and nonnegative')
    for value in (args.interior_smooth, args.knn_smooth, args.highlight_weight):
        if not np.isfinite(value) or value < 0:
            parser.error('Material loss weights must be finite and nonnegative')
    staged_steps = args.albedo_steps + args.roughness_steps
    if min(args.albedo_steps, args.roughness_steps) < 0 or staged_steps >= args.steps:
        parser.error('Stage lengths must be nonnegative and leave at least one joint step')
    if args.adaptive_knn and not args.knn_smooth:
        parser.error('--adaptive-knn requires a positive --knn-smooth')
    if args.knn_smooth and (args.smooth or args.interior_smooth):
        parser.error('--knn-smooth replaces image-space smoothing')
    if args.fix_roughness is not None and (staged_steps or args.interior_smooth or args.knn_smooth):
        parser.error('Roughness refinements require learned roughness')
    material_flags = (args.bvh, staged_steps, args.interior_smooth, args.knn_smooth, args.highlight_weight)
    if args.command != 'materials' and any(material_flags):
        parser.error('New material options apply to materials only. Evaluation reads the saved asset.')
    if args.fix_roughness is not None and not (0.05 <= args.fix_roughness <= 1.0):
        parser.error('--fix-roughness must be in [0.05, 1.0]')
    return args


def build_metadata(dataset):
    manifest = dataset.manifest
    impl_files = [Path(__file__).resolve(), PROJECT_ROOT / 't3dgs/backend.py']
    impl_hashes = {}
    for file_path in impl_files:
        rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
        impl_hashes[rel_path] = digest(file_path)

    return {
        'schema_version': '1.0.0',
        'dataset_sha256': dataset.fingerprint,
        'scene_id': manifest['scene_id'],
        'seed': 42,
        'backend_commit': 'a102f14c7e34b7bd5e421990e6f1593d39ebab83',
        'runtime': {
            'torch': str(torch.__version__),
            'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(),
        },
        'implementation_sha256': impl_hashes,
    }


def load_train_cache(dataset, training_frames):
    # 预先把训练帧的 rgb 和 mask 搬到显存，减少训练循环里的磁盘读取
    cache = {}
    for frame in training_frames:
        channels = dataset.load(frame)
        cache[frame['id']] = {
            'rgb': tensor(channels['rgb']).permute(2, 0, 1),
            'mask': tensor(channels['mask']).permute(2, 0, 1),
        }
    return cache


def sample_frame(step, frames):
    idx = int(np.random.default_rng(42 + step).integers(len(frames)))
    return frames[idx]


def to_numpy_cpu(geometry):
    result = {}
    for key, val in geometry.items():
        result[key] = val.detach().cpu().numpy().astype(np.float32)
    return result


def save_checkpoint(payload, path):
    temp_path = path.with_suffix('.tmp')
    torch.save(payload, temp_path)
    temp_path.replace(path)


def save_srgb_png(path, linear_rgb):
    clipped = np.maximum(linear_rgb, 0.0)
    srgb = np.where(
        clipped <= 0.0031308,
        12.92 * clipped,
        1.055 * (clipped ** (1.0 / 2.4)) - 0.055,
    )
    img_u8 = (np.clip(srgb, 0.0, 1.0) * 255).astype('uint8')
    Image.fromarray(img_u8).save(path)


def mean_valid(values):
    valid_vals = [v for v in values if v is not None]
    if not valid_vals:
        return None
    return float(np.mean(valid_vals))


def run_geometry(args, dataset, cameras, training_frames, cache, run_dir, metadata):
    folder = run_dir / 'geometry'
    folder.mkdir(exist_ok=True)
    ckpt_path = folder / 'checkpoint.pt'
    if ckpt_path.exists() and not args.resume:
        raise RuntimeError('Run exists; use --resume or new --run')

    # 在 [-0.7, 0.7]^3 内随机初始化高斯中心与单位法线，不使用真值几何
    pc = GaussianModel(0)
    rng = np.random.default_rng(42)
    xyz = rng.uniform(-0.7, 0.7, (args.points, 3)).astype(np.float32)
    normals = rng.normal(size=xyz.shape).astype(np.float32)
    normals = normals / np.linalg.norm(normals, axis=-1, keepdims=True)
    init_colors = np.full_like(xyz, 0.3)
    pc.create_from_pcd(BasicPointCloud(xyz, init_colors, normals), 1.0)

    param_names = ['_xyz', '_normal', '_scaling', '_rotation', '_opacity', '_shs_dc', '_shs_rest']
    learning_rates = [0.003, 0.01, 0.005, 0.001, 0.03, 0.01, 0.001]

    start_step = 0
    saved_ckpt = None
    if args.resume:
        saved_ckpt = torch.load(ckpt_path, weights_only=True, map_location='cuda')
        if saved_ckpt['dataset_sha256'] != dataset.fingerprint:
            raise ValueError('Dataset changed since checkpoint')
        if saved_ckpt['step'] >= args.steps:
            print('GEOMETRY_ALREADY_COMPLETE')
            print('几何阶段已达到目标步数，跳过训练。')
            return
        for name in param_names:
            setattr(pc, name, torch.nn.Parameter(saved_ckpt['parameters'][name]))
        start_step = saved_ckpt['step']

    param_groups = []
    for name, lr in zip(param_names, learning_rates):
        param_groups.append({'params': [getattr(pc, name)], 'lr': lr})
    optimizer = torch.optim.Adam(param_groups)
    if saved_ckpt is not None:
        optimizer.load_state_dict(saved_ckpt['optimizer'])

    # 几何重建只用第一盏训练灯，避免多光照混叠干扰形状收敛
    manifest = dataset.manifest
    first_train_light = next(
        k for k, light in manifest['lights'].items() if light['split'] == 'train'
    )
    geo_frames = [f for f in training_frames if f['light_id'] == first_train_light]
    if not geo_frames:
        raise ValueError(f'No training frames for first training light: {first_train_light}')

    history = []
    if saved_ckpt is not None:
        history = json.loads((folder / 'run.json').read_text(encoding='utf-8'))['history']

    for step in range(start_step, args.steps):
        frame = sample_frame(step, geo_frames)
        target = cache[frame['id']]
        geometry = {
            'xyz': pc.get_xyz,
            'normal_ws': pc.get_normal,
            'scale': pc.get_scaling,
            'rotation_wxyz': pc.get_rotation,
            'opacity': pc.get_opacity,
        }
        out = rasterize(
            geometry,
            cameras[frame['camera_id']],
            sh=pc.get_shs,
            features=pc.get_normal,
            backward_geometry=True,
            pseudo=True,
        )

        color_loss = (out['rgb'] - target['rgb']).abs().mean()
        ssim_loss = 1.0 - ssim(out['rgb'], target['rgb'])
        mask_loss = F.binary_cross_entropy(out['alpha'].clamp(1e-5, 1.0 - 1e-5), target['mask'])
        normal_diff = out['features'] - out['pseudo_normal'].detach()
        normal_loss = ((normal_diff ** 2) * target['mask']).mean()

        loss = 0.8 * color_loss + 0.2 * ssim_loss + 0.1 * mask_loss + 0.01 * normal_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite geometry loss')
        optimizer.step()

        if step % 50 == 0 or step == args.steps - 1:
            entry = {
                'step': step + 1,
                'loss': loss.item(),
                'rgb_l1': color_loss.item(),
            }
            history.append(entry)
            print(entry, flush=True)

    pc.save_ply(str(folder / 'native_raw.ply'))
    np.savez_compressed(folder / 'geometry.npz', **to_numpy_cpu(geometry_arrays(pc)))

    raw_params = {name: getattr(pc, name).detach() for name in param_names}
    save_checkpoint(
        {
            'step': args.steps,
            **metadata,
            'parameters': raw_params,
            'optimizer': optimizer.state_dict(),
        },
        ckpt_path,
    )
    write_json(
        folder / 'run.json',
        {
            **metadata,
            'stage': 'geometry',
            'geometry_init': 'random_volume_bbox',
            'truth_geometry_used': False,
            'sh_degree': 0,
            'gaussian_count': len(pc.get_xyz),
            'densification': False,
            'steps': args.steps,
            'geometry_sha256': digest(folder / 'geometry.npz'),
            'args': vars(args),
            'history': history,
        },
    )


def restore_optimizer_groups(saved_ckpt, opt_params):
    # 兼容早期单参数组 checkpoint，续训时按原分组结构恢复
    saved_groups = saved_ckpt['optimizer']['param_groups']
    flat_indices = [idx for group in saved_groups for idx in group['params']]
    if flat_indices != list(range(len(opt_params))):
        raise ValueError('Incompatible material optimizer layout')

    restored = []
    for group in saved_groups:
        group_cfg = {k: v for k, v in group.items() if k != 'params'}
        group_cfg['params'] = [opt_params[idx] for idx in group['params']]
        restored.append(group_cfg)
    return restored


@torch.no_grad()
def gaussian_neighbors(xyz):
    # 几何已冻结，只需建一次邻域。显式排除自身，兼容中心重合的高斯。
    distances = torch.cdist(xyz, xyz)
    distances.fill_diagonal_(float('inf'))
    count = min(8, len(xyz) - 1)
    return distances.topk(count, largest=False).indices


def update_sensitivity(sensitivity, rgb, mask, roughness):
    # 只测量当前训练帧的前景响应，避免把平滑项本身的梯度计入观测。
    brightness = (rgb * mask).sum()
    gradient, = torch.autograd.grad(brightness, roughness, retain_graph=True)
    sensitivity.lerp_(gradient.detach().abs(), 0.02)


def knn_roughness_loss(albedo, roughness, neighbors, sensitivity=None):
    # 反照率只用于判断颜色相似度，避免平滑项通过改变颜色来降低权重。
    colors = albedo.detach()
    color_diff = colors[:, None] - colors[neighbors]
    weights = torch.exp(-color_diff.square().sum(dim=-1, keepdim=True) / 0.02)
    neighbor_values = roughness[neighbors]
    if sensitivity is not None:
        # 响应强的点更多保留自身估计，响应弱的点优先向高响应邻居靠拢。
        confidence = sensitivity / (sensitivity + sensitivity.mean().clamp_min(1e-8))
        weights = weights * (1 - confidence[:, None]) * (0.2 + 1.8 * confidence[neighbors])
        # 单向更新中心点，避免低响应点反过来拉动高响应邻居。
        neighbor_values = neighbor_values.detach()
    roughness_diff = roughness[:, None] - neighbor_values
    return (weights * roughness_diff.abs()).mean()


def interior_roughness_loss(out, target):
    roughness = out['features'][3:4]
    valid = (target['mask'] > 0.99) & (out['alpha'] > 0.95)
    loss = roughness.new_zeros(())
    count = roughness.new_zeros(())
    for axis in (1, 2):
        # 只比较前景内部的相邻像素，避免背景把轮廓处的粗糙度拉低。
        length = valid.size(axis) - 1
        pairs = valid.narrow(axis, 0, length) & valid.narrow(axis, 1, length)
        edge = target['rgb'].diff(dim=axis).abs().mean(dim=0, keepdim=True)
        loss = loss + (roughness.diff(dim=axis).abs() * pairs * torch.exp(-10 * edge)).sum()
        count = count + pairs.sum()
    return loss / count.clamp_min(1)


def run_materials(args, dataset, cameras, training_frames, cache, run_dir, metadata):
    folder = run_dir / 'materials'
    folder.mkdir(exist_ok=True)
    ckpt_path = folder / 'checkpoint.pt'
    if ckpt_path.exists() and not args.resume:
        raise RuntimeError('Run exists; use --resume or new --run')

    provenance = json.loads((run_dir / 'geometry/run.json').read_text(encoding='utf-8'))
    if provenance['dataset_sha256'] != dataset.fingerprint:
        raise ValueError('Geometry/dataset mismatch')
    if digest(run_dir / 'geometry/geometry.npz') != provenance['geometry_sha256']:
        raise ValueError('Geometry file checksum mismatch')

    material_options = {
        'fix_roughness': args.fix_roughness,
        'single_light': args.single_light,
        'visibility': {'offset': 0.05, 'opacity_floor': 0.3} if args.bvh else None,
        'interior_smooth': args.interior_smooth,
        'knn_smooth': args.knn_smooth,
        'adaptive_knn': args.adaptive_knn,
        'highlight_weight': args.highlight_weight,
        'albedo_steps': args.albedo_steps,
        'roughness_steps': args.roughness_steps,
    }
    saved_ckpt = None
    start_step = 0
    history = []
    if args.resume:
        saved_ckpt = torch.load(ckpt_path, weights_only=True, map_location='cuda')
        if (
            saved_ckpt['dataset_sha256'] != dataset.fingerprint
            or saved_ckpt['geometry_sha256'] != provenance['geometry_sha256']
        ):
            raise ValueError('Resume provenance mismatch')
        default_opts = {
            'fix_roughness': None,
            'single_light': False,
            'visibility': None,
            'interior_smooth': 0.0,
            'knn_smooth': 0.0,
            'adaptive_knn': False,
            'highlight_weight': 0.0,
            'albedo_steps': 0,
            'roughness_steps': 0,
        }
        if {**default_opts, **saved_ckpt.get('material_options', {})} != material_options:
            raise ValueError('Material ablation options changed since checkpoint')
        prev_run = json.loads((folder / 'run.json').read_text(encoding='utf-8'))
        if prev_run['args'].get('smooth', 0.0) != args.smooth:
            raise ValueError('Smoothing weight changed since checkpoint; use a new run')
        if saved_ckpt['step'] >= args.steps:
            print('MATERIALS_ALREADY_COMPLETE')
            print('材质阶段已达到目标步数，跳过训练。')
            return
        start_step = saved_ckpt['step']
        history = prev_run['history']

    # 读取并冻结阶段一几何参数
    with np.load(run_dir / 'geometry/geometry.npz', allow_pickle=False) as geo_pkg:
        geometry = {k: tensor(geo_pkg[k]) for k in geo_pkg.files}

    raw_albedo = torch.nn.Parameter(torch.zeros_like(geometry['xyz']))
    raw_roughness = torch.nn.Parameter(torch.zeros_like(geometry['opacity']))

    if args.fix_roughness is not None:
        opt_params = [raw_albedo]
        param_groups = [{'params': [raw_albedo], 'lr': 0.025}]
    else:
        opt_params = [raw_albedo, raw_roughness]
        param_groups = [
            {'params': [raw_albedo], 'lr': 0.025},
            {'params': [raw_roughness], 'lr': 0.08},
        ]

    if saved_ckpt is not None:
        param_groups = restore_optimizer_groups(saved_ckpt, opt_params)
        with torch.no_grad():
            raw_albedo.copy_(saved_ckpt['raw_albedo'])
            raw_roughness.copy_(saved_ckpt['raw_roughness'])

    optimizer = torch.optim.Adam(param_groups)
    if saved_ckpt is not None:
        optimizer.load_state_dict(saved_ckpt['optimizer'])

    manifest = dataset.manifest
    if args.single_light:
        first_train_light = next(
            k for k, light in manifest['lights'].items() if light['split'] == 'train'
        )
        mat_frames = [f for f in training_frames if f['light_id'] == first_train_light]
        if not mat_frames:
            raise ValueError(f'No training frames for first training light: {first_train_light}')
    else:
        mat_frames = training_frames

    visibility = {}
    if args.bvh:
        lights = {f['light_id']: manifest['lights'][f['light_id']] for f in mat_frames}
        visibility = trace_lights(geometry, lights, **material_options['visibility'])

    if args.knn_smooth:
        neighbors = gaussian_neighbors(geometry['xyz'])
    sensitivity = None
    if args.adaptive_knn:
        sensitivity = torch.zeros_like(raw_roughness)
        if args.resume:
            sensitivity.copy_(saved_ckpt['sensitivity'])

    for step in range(start_step, args.steps):
        frame = sample_frame(step, mat_frames)
        target = cache[frame['id']]

        albedo = raw_albedo.sigmoid()
        if args.fix_roughness is not None:
            roughness = torch.full_like(geometry['opacity'], args.fix_roughness)
        else:
            roughness = 0.05 + 0.95 * raw_roughness.sigmoid()

        out = pbr_render(
            geometry,
            albedo,
            roughness,
            cameras[frame['camera_id']],
            manifest['lights'][frame['light_id']],
            visibility.get(frame['light_id']),
        )
        rgb_loss = masked_l1(out['rgb'], target['rgb'], target['mask'])

        # 参考平滑项的边缘权重为 3 通道 RGB，Albedo(3ch) 与 Roughness(1ch) 需分开计算
        if args.smooth:
            smooth_a = first_order_edge_aware_loss(out['features'][:3] * target['mask'], target['rgb'])
            smooth_r = first_order_edge_aware_loss(out['features'][3:4] * target['mask'], target['rgb'])
            smooth_loss = smooth_a + smooth_r
        else:
            smooth_loss = rgb_loss * 0.0

        data_loss = rgb_loss
        if args.highlight_weight:
            brightness = target['rgb'].amax(dim=0, keepdim=True).clamp(0, 1)
            weights = target['mask'] * (1 + args.highlight_weight * brightness)
            data_loss = masked_l1(out['rgb'], target['rgb'], weights)
        loss = data_loss + args.smooth * smooth_loss
        if args.interior_smooth:
            loss = loss + args.interior_smooth * interior_roughness_loss(out, target)
        if args.knn_smooth:
            if args.adaptive_knn:
                update_sensitivity(sensitivity, out['rgb'], target['mask'], roughness)
            knn_loss = knn_roughness_loss(albedo, roughness, neighbors, sensitivity)
            loss = loss + args.knn_smooth * knn_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        grads_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in opt_params)
        if not torch.isfinite(loss) or not grads_ok:
            raise RuntimeError('Nonfinite material loss/gradient')

        # 梯度设为 None，避免 Adam 用已有动量更新当前阶段冻结的参数。
        if step < args.albedo_steps:
            raw_roughness.grad = None
        elif step < args.albedo_steps + args.roughness_steps:
            raw_albedo.grad = None
        optimizer.step()

        if step % 50 == 0 or step == args.steps - 1:
            r_grad = raw_roughness.grad.abs().mean().item() if raw_roughness.grad is not None else None
            entry = {
                'step': step + 1,
                'loss': loss.item(),
                'rgb_l1': rgb_loss.item(),
                'smooth': smooth_loss.item(),
                'grad_albedo_mean_abs': raw_albedo.grad.abs().mean().item() if raw_albedo.grad is not None else None,
                'grad_roughness_mean_abs': r_grad,
            }
            if args.knn_smooth:
                entry['knn_loss'] = knn_loss.item()
            if args.adaptive_knn:
                entry['sensitivity_mean'] = sensitivity.mean().item()
            history.append(entry)
            print(entry, flush=True)

    export_arrays = to_numpy_cpu(geometry)
    if args.fix_roughness is not None:
        final_roughness = np.full_like(export_arrays['opacity'], args.fix_roughness)
    else:
        final_roughness = (0.05 + 0.95 * raw_roughness.sigmoid()).detach().cpu().numpy()
    export_arrays['albedo'] = raw_albedo.sigmoid().detach().cpu().numpy()
    export_arrays['roughness'] = final_roughness

    save_asset(
        run_dir / 'asset',
        export_arrays,
        {
            **metadata,
            'geometry_sha256': provenance['geometry_sha256'],
            'geometry_init': provenance['geometry_init'],
            'geometry_steps': provenance['steps'],
            'material_steps': args.steps,
            'truth_material_supervision': False,
            'material_options': material_options,
            'loss': 'masked_linear_rgb_l1 + optional_image_edge_aware_smooth'
                    + (' + interior_roughness_tv' if args.interior_smooth else '')
                    + (' + albedo_weighted_knn_roughness_tv' if args.knn_smooth else '')
                    + (' (adaptive directed KNN)' if args.adaptive_knn else '')
                    + (' (brightness-weighted RGB)' if args.highlight_weight else ''),
        },
    )
    save_checkpoint(
        {
            'step': args.steps,
            **metadata,
            'geometry_sha256': provenance['geometry_sha256'],
            'material_options': material_options,
            'raw_albedo': raw_albedo.detach(),
            'raw_roughness': raw_roughness.detach(),
            'sensitivity': sensitivity,
            'optimizer': optimizer.state_dict(),
        },
        ckpt_path,
    )
    opt_summary = [
        {'parameter_count': len(group['params']), 'lr': group['lr']}
        for group in optimizer.param_groups
    ]
    write_json(
        folder / 'run.json',
        {
            **metadata,
            'args': vars(args),
            'optimizer_groups': opt_summary,
            'history': history,
        },
    )


def run_evaluate(dataset, cameras, run_dir, metadata):
    arrays, asset_meta = load_asset(run_dir / 'asset')
    if asset_meta['dataset_sha256'] != dataset.fingerprint:
        raise ValueError('Asset/dataset mismatch')

    geometry = {
        k: tensor(v) for k, v in arrays.items() if k not in ('albedo', 'roughness')
    }
    albedo = tensor(arrays['albedo'])
    roughness = tensor(arrays['roughness'])

    eval_dir = run_dir / 'evaluation'
    eval_dir.mkdir(exist_ok=True)
    manifest = dataset.manifest
    metrics_by_split = defaultdict(list)
    settings = asset_meta.get('material_options', {}).get('visibility')
    visibility = trace_lights(geometry, manifest['lights'], **settings) if settings else {}

    with torch.no_grad():
        for frame in dataset.frames():
            if frame['split'] == 'unused':
                continue
            target = dataset.load(frame)
            out = pbr_render(
                geometry,
                albedo,
                roughness,
                cameras[frame['camera_id']],
                manifest['lights'][frame['light_id']],
                visibility.get(frame['light_id']),
            )

            pred = {}
            for key, val in out.items():
                if key != 'pseudo_normal':
                    pred[key] = val.permute(1, 2, 0).cpu().numpy()

            rgb = pred['rgb']
            mask = target['mask']
            denom = 3.0 * mask.sum() + 1e-8
            mae = float((np.abs(rgb - target['rgb']) * mask).sum() / denom)
            mse = float((((rgb - target['rgb']) ** 2) * mask).sum() / denom)
            psnr = float(-10.0 * np.log10(max(mse, 1e-12)))

            # 仅在真值内部表面与预测高覆盖交集上统计材质误差
            gt_valid = target['valid_surface'][..., 0] > 0.5
            valid = gt_valid & (pred['alpha'][..., 0] > 0.95)
            pred_albedo = pred['features'][..., :3]
            pred_roughness = pred['features'][..., 3:4]

            albedo_mae = (
                float(np.abs(pred_albedo[valid] - target['albedo'][valid]).mean())
                if valid.any()
                else None
            )
            roughness_mae = (
                float(np.abs(pred_roughness[valid] - target['roughness'][valid]).mean())
                if valid.any()
                else None
            )

            frame_record = {
                'frame_id': frame['id'],
                'rgb_mae': mae,
                'psnr_peak_1': psnr,
                'material_valid_pixels': int(valid.sum()),
                'material_coverage': float(valid.sum() / max(1, int(gt_valid.sum()))),
                'albedo_mae': albedo_mae,
                'roughness_mae': roughness_mae,
            }
            metrics_by_split[frame['split']].append(frame_record)

            frame_id = frame['id']
            np.savez_compressed(eval_dir / f'{frame_id}.npz', **pred)
            save_srgb_png(eval_dir / f'{frame_id}_prediction.png', rgb)
            save_srgb_png(eval_dir / f'{frame_id}_reference.png', target['rgb'])

            # 5 合 1 调试图：预测 RGB | 真值 RGB | 4 倍误差 | 预测 Albedo | 预测 Roughness
            err_vis = np.clip(np.abs(rgb - target['rgb']) * 4.0, 0.0, 1.0)
            rough_vis = np.repeat(np.clip(pred_roughness, 0.0, 1.0), 3, axis=-1)
            debug_views = [
                np.clip(rgb, 0.0, 1.0),
                np.clip(target['rgb'], 0.0, 1.0),
                err_vis,
                np.clip(pred_albedo, 0.0, 1.0),
                rough_vis,
            ]
            debug_strip = (np.concatenate(debug_views, axis=1) * 255).astype('uint8')
            Image.fromarray(debug_strip).save(eval_dir / f'{frame_id}_debug.png')

    metric_names = ('rgb_mae', 'psnr_peak_1', 'albedo_mae', 'roughness_mae', 'material_coverage')
    summary = {}
    for split_name, items in metrics_by_split.items():
        split_stats = {'frames': len(items)}
        for key in metric_names:
            split_stats[key] = mean_valid([item[key] for item in items])
        summary[split_name] = split_stats

    write_json(
        eval_dir / 'metrics.json',
        {
            **metadata,
            'summary': summary,
            'material_options': asset_meta.get('material_options', {}),
            'per_frame': metrics_by_split,
            'protocol': 'foreground linear RGB; fixed peak=1; material maps alpha-normalized; alpha>.95 and interior GT mask',
        },
    )
    print(json.dumps(summary, indent=2))


def main():
    args = parse_args()
    dataset = Dataset(args.dataset)
    report = dataset.validate()

    run_dir = Path(args.run).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.command == 'validate':
        print(json.dumps(report, indent=2))
        return

    torch.manual_seed(42)
    manifest = dataset.manifest
    cameras = {k: camera_from_record(c) for k, c in manifest['cameras'].items()}
    metadata = build_metadata(dataset)

    if args.command == 'evaluate':
        run_evaluate(dataset, cameras, run_dir, metadata)
        return

    training_frames = dataset.frames('train')
    cache = load_train_cache(dataset, training_frames)
    if args.command == 'geometry':
        run_geometry(args, dataset, cameras, training_frames, cache, run_dir, metadata)
    else:
        run_materials(args, dataset, cameras, training_frames, cache, run_dir, metadata)


if __name__ == '__main__':
    main()

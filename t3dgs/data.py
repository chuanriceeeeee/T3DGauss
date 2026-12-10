"""读取标准数据集，检查帧划分、相机参数和图像通道。"""
import hashlib
import json
from pathlib import Path

import numpy as np

CHANNELS = {
    'rgb': 3,
    'mask': 1,
    'albedo': 3,
    'roughness': 1,
    'normal_ws': 3,
    'position_ws': 3,
    'depth_z': 1,
    'valid_surface': 1,
}

IMAGE_CONVENTIONS = {
    'origin': 'top_left',
    'layout': 'HWC',
    'dtype': 'float32',
    'pixel_centers': 'u+0.5,v+0.5',
    'depth': 'positive_camera_z',
    'normal': 'world_unit',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    # 完整写出后再替换，进程中断时旧清单仍能读取。
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target.with_suffix(target.suffix + '.tmp')
    temp_path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp_path.replace(target)


def safe_path(root, relative):
    if Path(relative).is_absolute():
        raise ValueError('Interface paths must be relative')
    root_dir = Path(root).resolve()
    full_path = (root_dir / relative).resolve()
    if not full_path.is_relative_to(root_dir):
        raise ValueError('Path outside dataset/asset root')
    return full_path


def split_name(camera_split, light_split):
    if camera_split not in ('train', 'val', 'test') or light_split not in ('train', 'val', 'test'):
        raise ValueError('Invalid camera or light split')

    # 验证机位和测试灯的组合，以及反过来的组合，都不参与评测。
    if 'test' in (camera_split, light_split):
        if 'val' in (camera_split, light_split):
            return 'unused'
        if camera_split == light_split:
            return 'test_joint'
        return 'test_view' if camera_split == 'test' else 'test_light'

    if 'val' in (camera_split, light_split):
        if camera_split == light_split:
            return 'val_joint'
        return 'val_view' if camera_split == 'val' else 'val_light'

    return 'train'


class Dataset:
    def __init__(self, root):
        self.root = Path(root).resolve()
        manifest_path = self.root / 'manifest.json'
        self.manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if self.manifest['schema_version'] != '1.0.0':
            raise ValueError('Unsupported dataset schema')
        self.fingerprint = digest(manifest_path)

    def frames(self, split=None):
        result = []
        for frame in self.manifest['frames']:
            if split is None or frame['split'] == split:
                result.append(frame)
        return result

    def load(self, frame):
        npz_path = safe_path(self.root, frame['npz'])
        with np.load(npz_path, allow_pickle=False) as package:
            return {key: package[key] for key in CHANNELS}

    def validate(self):
        manifest = self.manifest
        expected_world = {'handedness': 'right', 'up': '+Z', 'unit': 'meter'}
        if (
            manifest['world'] != expected_world
            or manifest['image']['rgb'] != 'scene_linear_premultiplied_black'
        ):
            raise ValueError('Unsupported coordinate/color conventions')

        for key, expected_val in IMAGE_CONVENTIONS.items():
            if manifest['image'][key] != expected_val:
                raise ValueError(f'Unsupported image convention: {key}')

        if not self.frames('train') or not self.frames('test_light'):
            raise ValueError('Missing training or held-out-light observations')

        seen_ids = set()
        reproj_errors = []

        for frame in self.frames():
            frame_id = frame['id']
            if frame_id in seen_ids:
                raise ValueError('Duplicate frame ID')
            seen_ids.add(frame_id)

            camera = manifest['cameras'][frame['camera_id']]
            light = manifest['lights'][frame['light_id']]

            cam_k = np.asarray(camera['K'])
            if (
                cam_k.shape != (3, 3)
                or not np.isfinite(cam_k).all()
                or cam_k[0, 0] <= 0
                or cam_k[1, 1] <= 0
                or not np.allclose(cam_k[2], [0, 0, 1])
            ):
                raise ValueError('Invalid camera intrinsics')

            radiance = np.asarray(light['radiance'])
            if radiance.shape != (3,) or not np.isfinite(radiance).all() or (radiance < 0).any():
                raise ValueError('Invalid light radiance')

            if frame['split'] != split_name(camera['split'], light['split']):
                raise ValueError('Split leakage/mismatch')

            c2w = np.array(camera['camera_to_world_cv'])
            if (
                c2w.shape != (4, 4)
                or not np.isfinite(c2w).all()
                or not np.allclose(c2w[3], [0, 0, 0, 1])
            ):
                raise ValueError('Invalid camera transform')
            rot = c2w[:3, :3]
            if (
                not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rot), 1.0, atol=1e-5)
            ):
                raise ValueError('Invalid camera rotation')

            direction = np.asarray(light['direction_ws'])
            if direction.shape != (3,) or not np.isclose(np.linalg.norm(direction), 1.0, atol=1e-5):
                raise ValueError('Light direction must be a unit 3-vector')

            if digest(safe_path(self.root, frame['npz'])) != frame['sha256']:
                raise ValueError('Frame checksum mismatch')

            channels = self.load(frame)
            height, width = camera['height'], camera['width']
            for name, ch_count in CHANNELS.items():
                arr = channels[name]
                if (
                    arr.dtype != np.float32
                    or arr.shape != (height, width, ch_count)
                    or not np.isfinite(arr).all()
                ):
                    raise ValueError(f'Invalid channel {name}: {frame_id}')

            for name in ('mask', 'albedo', 'roughness', 'valid_surface'):
                if channels[name].min() < -1e-5 or channels[name].max() > 1.0 + 1e-5:
                    raise ValueError(f'Invalid range {name}')

            valid = channels['valid_surface'][..., 0] > 0.5
            if not valid.any():
                raise ValueError('No interior surface pixels')

            normal_norms = np.linalg.norm(channels['normal_ws'][valid], axis=-1)
            if not np.allclose(normal_norms, 1.0, atol=1e-4):
                raise ValueError('Invalid surface normal')

            # 用 AOV 里的世界坐标反投影，检查导出的深度和相机是否对得上。
            positions = channels['position_ws'][valid]
            w2c = np.linalg.inv(c2w)
            pos_cam = np.c_[positions, np.ones(len(positions))] @ w2c.T
            gt_depth = channels['depth_z'][..., 0][valid]
            if (pos_cam[:, 2] <= 0).any() or not np.allclose(pos_cam[:, 2], gt_depth, atol=1e-4):
                raise ValueError('Depth/camera mismatch')

            proj = pos_cam[:, :3] @ cam_k.T
            proj_uv = proj[:, :2] / proj[:, 2:3]
            row_v, col_u = np.nonzero(valid)
            gt_uv = np.c_[col_u + 0.5, row_v + 0.5]
            reproj_errors.extend(np.linalg.norm(proj_uv - gt_uv, axis=-1).tolist())

        median_err = float(np.median(reproj_errors))
        if median_err > 0.75:
            raise ValueError(f'Camera reprojection mismatch: {median_err} pixels')

        split_counts = {}
        for split in sorted({f['split'] for f in self.frames()}):
            split_counts[split] = len(self.frames(split))

        return {
            'status': 'PASS',
            'frames': len(seen_ids),
            'dataset_sha256': self.fingerprint,
            'median_reprojection_error_px': median_err,
            'splits': split_counts,
        }

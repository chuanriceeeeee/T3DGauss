"""已激活物理高斯资产的双格式（NPZ + 二进制 PLY）读写与一致性校验。"""
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from t3dgs.data import digest, safe_path, write_json

SHAPES = {
    'xyz': 3,
    'scale': 3,
    'rotation_wxyz': 4,
    'opacity': 1,
    'normal_ws': 3,
    'albedo': 3,
    'roughness': 1,
}

PLY_FIELDS = {
    'xyz': ['x', 'y', 'z'],
    'scale': ['scale_x', 'scale_y', 'scale_z'],
    'rotation_wxyz': ['quat_w', 'quat_x', 'quat_y', 'quat_z'],
    'opacity': ['opacity'],
    'normal_ws': ['nx', 'ny', 'nz'],
    'albedo': ['albedo_r', 'albedo_g', 'albedo_b'],
    'roughness': ['roughness'],
}


def validate_arrays(arrays):
    count = len(arrays['xyz'])
    if count < 4:
        raise ValueError('Asset needs at least 4 Gaussians')

    for key, width in SHAPES.items():
        val = arrays[key]
        if val.shape != (count, width) or val.dtype != np.float32 or not np.isfinite(val).all():
            raise ValueError(f'Invalid asset array {key}')

    if (arrays['scale'] <= 0).any():
        raise ValueError('Scale must be activated and positive')

    for key in ('albedo', 'roughness', 'opacity'):
        if (arrays[key] < 0).any() or (arrays[key] > 1).any():
            raise ValueError(f'Invalid range {key}')

    for key in ('normal_ws', 'rotation_wxyz'):
        norms = np.linalg.norm(arrays[key], axis=-1)
        if not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError(f'Invalid unit vector {key}')


def save_asset(root, arrays, metadata):
    root_dir = Path(root)
    root_dir.mkdir(parents=True, exist_ok=True)

    clean_arrays = {}
    for key, val in arrays.items():
        clean_arrays[key] = np.asarray(val, dtype=np.float32)
    validate_arrays(clean_arrays)

    npz_path = root_dir / 'gaussians.npz'
    ply_path = root_dir / 'gaussians.ply'
    np.savez_compressed(npz_path, **clean_arrays)

    # 同步导出小端二进制 PLY，方便通用 3D 工具读取
    dtype_spec = []
    for col_names in PLY_FIELDS.values():
        for name in col_names:
            dtype_spec.append((name, '<f4'))

    num_gaussians = len(clean_arrays['xyz'])
    vertices = np.empty(num_gaussians, dtype=dtype_spec)
    for key, col_names in PLY_FIELDS.items():
        for col_idx, col_name in enumerate(col_names):
            vertices[col_name] = clean_arrays[key][:, col_idx]

    ply_element = PlyElement.describe(vertices, 'vertex')
    PlyData([ply_element], text=False, byte_order='<').write(str(ply_path))

    asset_meta = {
        **metadata,
        'schema_version': '1.0.0',
        'representation': 'physical_pbr_gaussians',
        'world': {'up': '+Z', 'handedness': 'right', 'unit': 'meter'},
        'parameters': 'activated_physical',
        'files': {
            'gaussians.npz': {'path': 'gaussians.npz', 'sha256': digest(npz_path)},
            'gaussians.ply': {'path': 'gaussians.ply', 'sha256': digest(ply_path)},
        },
        'count': num_gaussians,
        'roughness_semantics': 'perceptual_r; GGX alpha=r^2',
        'shading': (
            'Lambert + GGX; dielectric F0=0.04; directional Gaussian BVH visibility; no indirect'
            if metadata.get('material_options', {}).get('visibility')
            else 'Lambert + baseline GGX; dielectric F0=0.04; directional lights; no visibility/indirect'
        ),
    }
    write_json(root_dir / 'asset.json', asset_meta)


def load_asset(root):
    root_dir = Path(root)
    meta = json.loads((root_dir / 'asset.json').read_text(encoding='utf-8'))

    if (
        meta['schema_version'] != '1.0.0'
        or meta['parameters'] != 'activated_physical'
        or meta['representation'] != 'physical_pbr_gaussians'
    ):
        raise ValueError('Unsupported asset')
    if set(meta['files']) != {'gaussians.npz', 'gaussians.ply'}:
        raise ValueError('Missing asset file declarations')
    if meta['world'] != {'up': '+Z', 'handedness': 'right', 'unit': 'meter'}:
        raise ValueError('Unsupported asset coordinates')
    if not isinstance(meta['count'], int):
        raise ValueError('Invalid asset count')

    file_paths = {}
    for name, file_info in meta['files'].items():
        file_path = safe_path(root_dir, file_info['path'])
        if digest(file_path) != file_info['sha256']:
            raise ValueError('Asset checksum mismatch')
        file_paths[name] = file_path

    with np.load(file_paths['gaussians.npz'], allow_pickle=False) as package:
        arrays = {key: package[key] for key in SHAPES}
    validate_arrays(arrays)

    # 校验 PLY 与 NPZ 每个标量完全一致，防止双格式出现偏差
    ply_data = PlyData.read(str(file_paths['gaussians.ply']))
    if ply_data.text or ply_data.byte_order != '<':
        raise ValueError('PLY must use binary little-endian format')
    ply_vertex = ply_data['vertex']
    ordered_names = [name for names in PLY_FIELDS.values() for name in names]
    if any(name not in ply_vertex.data.dtype.names or ply_vertex[name].dtype != np.dtype('<f4')
           for name in ordered_names):
        raise ValueError('Invalid PLY vertex fields')
    expected = np.concatenate([arrays[key] for key in PLY_FIELDS], axis=1)
    actual = np.stack([ply_vertex[name] for name in ordered_names], axis=1)
    if meta['count'] != len(expected) or not np.array_equal(actual, expected):
        raise ValueError('PLY/NPZ mismatch')

    return arrays, meta

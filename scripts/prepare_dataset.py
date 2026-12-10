"""把 Blender 的多层 EXR 整理成训练用的 NPZ 和清单。"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyexr
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t3dgs.data import Dataset, digest, write_json, split_name

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', required=True)
args = parser.parse_args()
root = Path(args.dataset).resolve()
if (root / 'manifest.json').exists():
    print(json.dumps(Dataset(root).validate(), indent=2))
    sys.exit(0)
raw = json.loads((root / 'raw_manifest.json').read_text(encoding='utf-8'))
manifest = {
    'schema_version': '1.0.0',
    'scene_id': raw['scene_id'],
    'seed': raw['generator']['config']['seed'],
    'world': {'handedness': 'right', 'up': '+Z', 'unit': 'meter'},
    'image': {
        'origin': 'top_left',
        'layout': 'HWC',
        'dtype': 'float32',
        'rgb': 'scene_linear_premultiplied_black',
        'pixel_centers': 'u+0.5,v+0.5',
        'depth': 'positive_camera_z',
        'normal': 'world_unit',
    },
    'generator': raw['generator'],
    'cameras': {},
    'lights': raw['lights'],
    'frames': [],
}

# Blender 相机沿负 Z 看，训练相机沿正 Z 看，Y 轴也要随之翻转。
for key, camera in raw['cameras'].items():
    c2w = np.array(camera['camera_to_world_blender']) @ np.diag([1, -1, -1, 1])
    manifest['cameras'][key] = dict(camera, camera_to_world_cv=c2w.tolist())

(root / 'frames').mkdir(exist_ok=True)
(root / 'previews').mkdir(exist_ok=True)
for frame in raw['frames']:
    camera = manifest['cameras'][frame['camera_id']]
    with pyexr.open(str(root / frame['exr'])) as exr:
        get = lambda name: exr.get('ViewLayer.' + name).astype(np.float32)
        rgba, a, rough, normals, positions = get('Combined'), get('Albedo'), get('Roughness'), get('Normal'), get('PositionWS')
    mask = np.clip(rgba[..., 3:4], 0, 1)
    # AOV 带着覆盖率权重。材质和位置要除掉覆盖率，RGB 则保留黑底预乘。
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    valid = ((mask > .999) & (norm > .95)).astype(np.float32)
    normals = np.where(valid, normals / np.maximum(norm, 1e-8), 0)
    positions = np.where(valid, positions[..., :3] / np.maximum(mask, 1e-8), 0)
    w2c = np.linalg.inv(np.array(camera['camera_to_world_cv']))
    depth = positions @ w2c[2, :3] + w2c[2, 3]
    channels = dict(
        rgb=rgba[..., :3],
        mask=mask,
        albedo=np.clip(a[..., :3] / np.maximum(mask, 1e-8), 0, 1),
        roughness=np.clip(rough[..., :1] / np.maximum(mask, 1e-8), 0, 1),
        normal_ws=normals,
        position_ws=positions,
        depth_z=np.where(valid, depth[..., None], 0),
        valid_surface=valid,
    )
    relative = 'frames/' + frame['id'] + '.npz'
    np.savez_compressed(root / relative, **{k: v.astype(np.float32) for k, v in channels.items()})
    split = split_name(camera['split'], manifest['lights'][frame['light_id']]['split'])
    manifest['frames'].append(dict(frame, npz=relative, split=split, sha256=digest(root / relative)))

    linear = np.maximum(rgba[..., :3], 0)
    srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    Image.fromarray((np.clip(srgb, 0, 1) * 255).astype('uint8')).save(
        root / 'previews' / f'{frame["id"]}.png'
    )

write_json(root / 'manifest.json', manifest)
report = Dataset(root).validate()
write_json(root / 'validation.json', report)
print(json.dumps(report, indent=2))

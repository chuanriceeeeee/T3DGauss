"""Evaluate per-object material coverage and errors from existing evaluation NPZs."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t3dgs.data import Dataset, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--dataset', required=True)
parser.add_argument('--run', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()
dataset = Dataset(args.dataset)
objects = dataset.manifest['generator']['config']['objects']
colors = np.asarray([o['albedo'] for o in objects])
stats = defaultdict(lambda: defaultdict(list))
for frame in dataset.frames():
    if frame['split'] == 'unused':
        continue
    target = dataset.load(frame)
    with np.load(Path(args.run) / 'evaluation' / (frame['id'] + '.npz')) as package:
        alpha = package['alpha'][..., 0]
        features = package['features']
        predicted_depth = package['depth_z'][..., 0]
    distances = np.max(np.abs(target['albedo'][..., None, :] - colors), axis=-1)
    labels = distances.argmin(-1)
    interior = (target['valid_surface'][..., 0] > .5) & (distances.min(-1) < 1e-4)
    for index, obj in enumerate(objects):
        ground = interior & (labels == index)
        if not ground.any():
            continue
        valid = ground & (alpha > .95)
        row = {'frame_id': frame['id'], 'coverage': float(valid.sum() / ground.sum()),
               'valid_pixels': int(valid.sum()), 'gt_pixels': int(ground.sum())}
        if valid.any():
            normals = features[..., 4:7][valid]
            normals = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
            cosines = (normals * target['normal_ws'][valid]).sum(-1).clip(-1, 1)
            row.update(
                albedo_mae=float(np.abs(features[..., :3][valid] - target['albedo'][valid]).mean()),
                roughness_mae=float(np.abs(features[..., 3][valid] - target['roughness'][..., 0][valid]).mean()),
                predicted_roughness_mean=float(features[..., 3][valid].mean()),
                normal_angle_deg=float(np.degrees(np.arccos(cosines)).mean()),
                depth_mae_m=float(np.abs(predicted_depth[valid] - target['depth_z'][..., 0][valid]).mean()))
        stats[frame['split']][obj['name']].append(row)
summary = {}
for split, groups in stats.items():
    summary[split] = {}
    for name, rows in groups.items():
        fields = ('coverage', 'albedo_mae', 'roughness_mae', 'predicted_roughness_mean', 'normal_angle_deg', 'depth_mae_m')
        summary[split][name] = {key: float(np.mean([r[key] for r in rows if key in r]))
                               if any(key in r for r in rows) else None for key in fields}
        summary[split][name]['frames'] = len(rows)
write_json(args.output, {'dataset_sha256': dataset.fingerprint, 'run': str(Path(args.run).resolve()),
                        'protocol': 'per-frame averages; GT interior exact-material pixels; predicted alpha>0.95; normals compared with signed orientation',
                        'targets': {o['name']: {'albedo': o['albedo'], 'roughness': o['roughness']} for o in objects},
                        'summary': summary, 'per_frame': stats})
print('MATERIAL_DIAGNOSTICS_PASS', args.output)

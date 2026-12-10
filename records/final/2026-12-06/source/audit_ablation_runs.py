"""Verify the completed 3200-step ablations and export exact report tables."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t3dgs.asset import load_asset
from t3dgs.data import Dataset, digest, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', default='records/final/2026-12-06')
args = parser.parse_args()
output = Path(args.output)
dataset = Dataset('data/still_life_256_v1')
dataset.validate()
source = Path('outputs/still_life_256_main/geometry/geometry.npz')
geometry_sha = digest(source)
with np.load(source) as package:
    geometry = {k: package[k] for k in package.files}
labels = {'still_life_256_main_v3': '多光照＋学习 Roughness（v3）',
          'still_life_256_single_light': '单光照＋学习 Roughness',
          'still_life_256_fix_r05': '多光照＋固定 Roughness=0.5'}
runs = {}
for name, label in labels.items():
    root = Path('outputs') / name
    run = json.loads((root / 'materials/run.json').read_text(encoding='utf-8'))
    options = run['args']
    assert options['steps'] == 3200 and options['smooth'] == 0.0
    assert options['single_light'] == (name == 'still_life_256_single_light')
    assert options['fix_roughness'] == (0.5 if name == 'still_life_256_fix_r05' else None)
    assert run['dataset_sha256'] == dataset.fingerprint
    assert all(digest(path) == checksum for path, checksum in run['implementation_sha256'].items())
    assert digest(root / 'geometry/geometry.npz') == geometry_sha
    checkpoint = torch.load(root / 'materials/checkpoint.pt', map_location='cpu', weights_only=True)
    assert checkpoint['step'] == 3200 and checkpoint['geometry_sha256'] == geometry_sha
    rates = [g['lr'] for g in checkpoint['optimizer']['param_groups']]
    assert rates == ([0.025] if options['fix_roughness'] is not None else [0.025, 0.08])
    arrays, meta = load_asset(root / 'asset')
    assert len(arrays['xyz']) == 6144 and meta['dataset_sha256'] == dataset.fingerprint
    assert all(np.array_equal(geometry[k], arrays[k]) for k in geometry)
    if options['fix_roughness'] is not None:
        assert np.all(arrays['roughness'] == 0.5)
    metrics = json.loads((root / 'evaluation/metrics.json').read_text(encoding='utf-8'))
    assert metrics['dataset_sha256'] == dataset.fingerprint
    assert metrics['implementation_sha256'] == run['implementation_sha256']
    expected = {f['id'] for f in dataset.frames() if f['split'] != 'unused'}
    observed = [item['frame_id'] for values in metrics['per_frame'].values() for item in values]
    assert len(observed) == len(set(observed)) == 120 and set(observed) == expected
    # Independently recompute two stored frames instead of trusting printed summaries.
    checks = []
    for frame_id in ('c000_l006', 'c005_l007'):
        frame = next(f for f in dataset.frames() if f['id'] == frame_id)
        target = dataset.load(frame)
        with np.load(root / 'evaluation' / (frame_id + '.npz')) as prediction:
            mask = target['mask']
            delta = prediction['rgb'] - target['rgb']
            den = 3 * mask.sum() + 1e-8
            mae = float((np.abs(delta) * mask).sum() / den)
            psnr = float(-10 * np.log10(max(float((delta ** 2 * mask).sum() / den), 1e-12)))
        stored = next(item for item in metrics['per_frame'][frame['split']] if item['frame_id'] == frame_id)
        assert np.isclose(mae, stored['rgb_mae'], atol=1e-7) and np.isclose(psnr, stored['psnr_peak_1'], atol=1e-5)
        checks.append(frame_id)
    coverage = {split: float(np.mean([item['material_coverage'] for item in items]))
                for split, items in metrics['per_frame'].items()}
    runs[name] = {'label': label, 'args': options, 'optimizer_lrs': rates,
                  'implementation_sha256': run['implementation_sha256'],
                  'summary': metrics['summary'], 'material_coverage': coverage,
                  'independently_recomputed_frames': checks,
                  'asset_npz_sha256': digest(root / 'asset/gaussians.npz')}
write_json(output / 'ablation-summary.json', {'status': 'PASS', 'dataset_sha256': dataset.fingerprint,
           'geometry_sha256': geometry_sha, 'gaussian_count': 6144, 'runs': runs,
           'timing': 'Existing runs reused after verification; original wall times not recorded here.'})
lines = ['| 划分 | 配置 | PSNR ↑ | RGB MAE ↓ | Albedo MAE ↓ | Roughness MAE ↓ | 材质覆盖率 |',
         '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
for split in ('test_view', 'test_light', 'test_joint'):
    for info in runs.values():
        m = info['summary'][split]
        lines.append(f"| {split} | {info['label']} | {m['psnr_peak_1']:.4f} | {m['rgb_mae']:.5f} | {m['albedo_mae']:.5f} | {m['roughness_mae']:.5f} | {info['material_coverage'][split]:.2%} |")
(output / 'ablation-table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('ABLATION_AUDIT_PASS', output)
print('\n'.join(lines))

"""核验 3200 步消融实验产物的一致性，并导出最终报告汇总 JSON 与 Markdown 表格。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from t3dgs.asset import load_asset
from t3dgs.data import Dataset, digest, write_json


FINAL_RECORDS = PROJECT_ROOT / 'records/final/2026-12-06'
SOURCE_SNAPSHOT = FINAL_RECORDS / 'source'
SOURCE_FILES = {
    'scripts/pipeline.py': 'pipeline.py',
    't3dgs/backend.py': 'backend.py',
}

RUN_LABELS = {
    'still_life_256_main_v3': '多光照＋学习 Roughness（v3）',
    'still_life_256_single_light': '单光照＋学习 Roughness',
    'still_life_256_fix_r05': '多光照＋固定 Roughness=0.5',
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--archive', action='store_true', help='核验仓库附带的正式实验归档')
    inputs.add_argument('--runs-dir', type=Path, help='核验指定目录下重新训练的三组实验')
    parser.add_argument('--output', default='outputs/ablation_audit')
    return parser.parse_args()


def recompute_frame_metrics(dataset, eval_dir, frame_id):
    """独立重算单帧的 RGB MAE 与 PSNR，用于抽检 metrics.json 的可信度。"""
    frame = next(f for f in dataset.frames() if f['id'] == frame_id)
    target = dataset.load(frame)
    with np.load(eval_dir / f'{frame_id}.npz', allow_pickle=False) as prediction:
        mask = target['mask']
        delta = prediction['rgb'] - target['rgb']
        denom = 3.0 * mask.sum() + 1e-8
        mae = float((np.abs(delta) * mask).sum() / denom)
        mse = max(float((delta ** 2 * mask).sum() / denom), 1e-12)
        psnr = float(-10.0 * np.log10(mse))
    return frame['split'], mae, psnr


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_implementation(checksums):
    require(checksums.keys() == SOURCE_FILES.keys(), 'Unexpected implementation file list')
    for path_str, snapshot_name in SOURCE_FILES.items():
        candidates = (PROJECT_ROOT / path_str, SOURCE_SNAPSHOT / snapshot_name)
        require(
            any(path.is_file() and digest(path) == checksums[path_str] for path in candidates),
            f'Implementation hash mismatch: {path_str}',
        )


def audit_single_run(root, label, dataset, geometry, geometry_sha, archived):
    """逐项核验单个消融实验的超参、几何哈希、检查点、资产与评测指标。"""
    name = root.name
    run = json.loads((root / 'materials/run.json').read_text(encoding='utf-8'))
    options = run['args']

    require(options['steps'] == 3200 and options['smooth'] == 0.0, f'{name}: training settings mismatch')
    expected_options = {
        'single_light': name == 'still_life_256_single_light',
        'fix_roughness': 0.5 if name == 'still_life_256_fix_r05' else None,
    }
    require(all(options[key] == value for key, value in expected_options.items()), f'{name}: ablation settings mismatch')
    require(run['dataset_sha256'] == dataset.fingerprint, f'{name}: training dataset mismatch')

    implementation = run['implementation_sha256']
    verify_implementation(implementation)
    if not archived:
        require(digest(root / 'geometry/geometry.npz') == geometry_sha, f'{name}: geometry file hash mismatch')

    checkpoint = torch.load(
        root / 'materials/checkpoint.pt',
        map_location='cpu',
        weights_only=True,
    )
    require(checkpoint['step'] == 3200, f'{name}: checkpoint step mismatch')
    require(checkpoint['geometry_sha256'] == geometry_sha, f'{name}: checkpoint geometry mismatch')
    require(checkpoint['dataset_sha256'] == dataset.fingerprint, f'{name}: checkpoint dataset mismatch')
    require(checkpoint['implementation_sha256'] == implementation, f'{name}: checkpoint implementation mismatch')
    require(checkpoint['material_options'] == expected_options, f'{name}: checkpoint ablation settings mismatch')

    rates = [group['lr'] for group in checkpoint['optimizer']['param_groups']]
    expected_rates = [0.025] if options['fix_roughness'] is not None else [0.025, 0.08]
    require(rates == expected_rates, f'{name}: optimizer learning rates mismatch')

    arrays, meta = load_asset(root / 'asset')
    require(len(arrays['xyz']) == 6144 and meta['material_steps'] == 3200, f'{name}: asset count or step mismatch')
    require(meta['dataset_sha256'] == dataset.fingerprint, f'{name}: asset dataset mismatch')
    require(meta['geometry_sha256'] == geometry_sha, f'{name}: asset geometry hash mismatch')
    require(meta['implementation_sha256'] == implementation, f'{name}: asset implementation mismatch')
    for key in geometry:
        require(np.array_equal(geometry[key], arrays[key]), f'{name}: asset geometry mismatch: {key}')
    if options['fix_roughness'] is not None:
        require(np.all(arrays['roughness'] == options['fix_roughness']), f'{name}: exported roughness mismatch')

    metrics = json.loads((root / 'evaluation/metrics.json').read_text(encoding='utf-8'))
    require(metrics['dataset_sha256'] == dataset.fingerprint, f'{name}: evaluation dataset mismatch')
    require(metrics['implementation_sha256'] == implementation, f'{name}: evaluation implementation mismatch')

    expected_frames = {f['id']: f['split'] for f in dataset.frames() if f['split'] != 'unused'}
    observed_frames = {}
    for split, items in metrics['per_frame'].items():
        for item in items:
            frame_id = item['frame_id']
            require(frame_id not in observed_frames, f'{name}: duplicate frame {frame_id}')
            observed_frames[frame_id] = split
    require(len(observed_frames) == 120 and observed_frames == expected_frames, f'{name}: evaluation frames or splits mismatch')

    # 抽检两帧预测 NPZ，独立核对 MAE 与 PSNR
    checked_frames = []
    for frame_id in ('c000_l006', 'c005_l007'):
        split, mae, psnr = recompute_frame_metrics(dataset, root / 'evaluation', frame_id)
        stored = next(
            item for item in metrics['per_frame'][split] if item['frame_id'] == frame_id
        )
        require(np.isclose(mae, stored['rgb_mae'], atol=1e-7, rtol=0), f'{name}: RGB MAE mismatch for {frame_id}')
        require(np.isclose(psnr, stored['psnr_peak_1'], atol=1e-5, rtol=0), f'{name}: PSNR mismatch for {frame_id}')
        checked_frames.append(frame_id)

    coverage = {}
    require(metrics['summary'].keys() == metrics['per_frame'].keys(), f'{name}: summary splits mismatch')
    for split, items in metrics['per_frame'].items():
        summary = metrics['summary'][split]
        require(summary['frames'] == len(items), f'{name}: summary frame count mismatch for {split}')
        for key in ('rgb_mae', 'psnr_peak_1', 'albedo_mae', 'roughness_mae', 'material_coverage'):
            values = [item[key] for item in items if item[key] is not None]
            mean = float(np.mean(values)) if values else None
            if key == 'material_coverage':
                coverage[split] = mean
                if key not in summary:
                    continue
            stored = summary[key]
            matches = stored is None if mean is None else stored is not None and np.isclose(stored, mean, rtol=0, atol=1e-12)
            require(matches, f'{name}: {key} summary mismatch for {split}')

    return {
        'label': label,
        'args': options,
        'optimizer_lrs': rates,
        'implementation_sha256': run['implementation_sha256'],
        'summary': metrics['summary'],
        'material_coverage': coverage,
        'independently_recomputed_frames': checked_frames,
        'asset_npz_sha256': digest(root / 'asset/gaussians.npz'),
    }


def format_markdown_table(runs):
    """生成可直接粘贴进实验报告的消融指标 Markdown 表格。"""
    lines = [
        '| 划分 | 配置 | PSNR ↑ | RGB MAE ↓ | Albedo MAE ↓ | Roughness MAE ↓ | 材质覆盖率 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for split in ('test_view', 'test_light', 'test_joint'):
        for info in runs.values():
            m = info['summary'][split]
            cov = info['material_coverage'][split]
            row = (
                f"| {split} | {info['label']} | {m['psnr_peak_1']:.4f} | "
                f"{m['rgb_mae']:.5f} | {m['albedo_mae']:.5f} | "
                f"{m['roughness_mae']:.5f} | {cov:.2%} |"
            )
            lines.append(row)
    return '\n'.join(lines)


def main():
    args = parse_args()
    output = Path(args.output)

    dataset = Dataset(PROJECT_ROOT / 'data/still_life_256_v1')
    dataset.validate()

    if args.archive:
        runs_dir = FINAL_RECORDS
        geometry_source = runs_dir / 'geometry/geometry.npz'
    elif args.runs_dir is not None:
        runs_dir = args.runs_dir.resolve()
        geometry_source = runs_dir / 'still_life_256_main_v3/geometry/geometry.npz'
    else:
        runs_dir = PROJECT_ROOT / 'outputs'
        geometry_source = runs_dir / 'still_life_256_main/geometry/geometry.npz'
    geometry_sha = digest(geometry_source)
    with np.load(geometry_source, allow_pickle=False) as package:
        geometry = {key: package[key] for key in package.files}

    runs = {}
    for name, label in RUN_LABELS.items():
        runs[name] = audit_single_run(runs_dir / name, label, dataset, geometry, geometry_sha, args.archive)

    implementations = [info['implementation_sha256'] for info in runs.values()]
    require(all(item == implementations[0] for item in implementations), 'Ablation implementations differ')

    write_json(
        output / 'ablation-summary.json',
        {
            'status': 'PASS',
            'dataset_sha256': dataset.fingerprint,
            'geometry_sha256': geometry_sha,
            'gaussian_count': 6144,
            'runs': runs,
            'timing': 'Existing runs reused after verification; original wall times not recorded here.',
        },
    )

    table_text = format_markdown_table(runs)
    (output / 'ablation-table.md').write_text(table_text + '\n', encoding='utf-8')
    print('ABLATION_AUDIT_PASS', output)
    print(table_text)


if __name__ == '__main__':
    main()

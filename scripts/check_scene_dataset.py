"""校验合成场景数据集的构图边距、表面包围盒与材质 AOV 一致性，并生成全视角拼图。"""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t3dgs.data import Dataset, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    return parser.parse_args()


def load_object_specs(cfg):
    """提取物体配置列表，兼容早期单球体配置。"""
    if 'objects' in cfg:
        return cfg['objects']
    return [{
        'name': 'Target',
        'albedo': cfg['albedo'],
        'roughness': cfg['roughness'],
    }]


def make_preview_tile(preview_path, title):
    """读取单帧预览图并添加顶部标题栏。"""
    with Image.open(preview_path) as preview:
        tile = Image.new('RGB', (256, 280), '#202020')
        tile.paste(preview.convert('RGB').resize((256, 256)), (0, 24))
    ImageDraw.Draw(tile).text((6, 6), title, fill='white')
    return tile


def build_contact_sheet(tiles):
    """将所有视角预览图按每行最多 4 列拼接成总览图。"""
    columns = min(4, len(tiles))
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new('RGB', (columns * 256, rows * 280))
    for index, tile in enumerate(tiles):
        x = (index % columns) * 256
        y = (index // columns) * 280
        sheet.paste(tile, (x, y))
    return sheet


def main():
    args = parse_args()
    dataset = Dataset(args.dataset)
    validation = dataset.validate()

    cfg = dataset.manifest['generator']['config']
    objects = load_object_specs(cfg)
    colors = np.asarray([obj['albedo'] for obj in objects])
    roughness_gt = np.asarray([obj['roughness'] for obj in objects])

    stats = {}
    for obj in objects:
        stats[obj['name']] = {'interior_samples': 0, 'roughness_max_error': 0.0}

    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    minimum_margin = cfg['resolution']
    camera_tiles = []
    per_camera = {}

    all_frames = dataset.frames()
    audit_light = all_frames[0]['light_id']
    frames_by_camera = {
        frame['camera_id']: frame for frame in all_frames if frame['light_id'] == audit_light
    }
    for camera_id in dataset.manifest['cameras']:
        # 本征 AOV 与光照无关，每个视角检查同一盏光
        frame = frames_by_camera.get(camera_id)
        if frame is None:
            raise ValueError(f'No frame for audit light {audit_light}: {camera_id}')
        arrays = dataset.load(frame)

        mask = arrays['mask'][..., 0] > 0
        ys, xs = np.nonzero(mask)
        if not xs.size:
            raise ValueError(f'Empty foreground mask: {camera_id}')
        margin = int(min(
            xs.min(),
            ys.min(),
            mask.shape[1] - 1 - xs.max(),
            mask.shape[0] - 1 - ys.max(),
        ))
        minimum_margin = min(minimum_margin, margin)
        if margin < 1:
            raise ValueError(f'Foreground touches image border: {camera_id}')

        valid = arrays['valid_surface'][..., 0] > 0.5
        positions = arrays['position_ws'][valid]
        lower = np.minimum(lower, positions.min(axis=0))
        upper = np.maximum(upper, positions.max(axis=0))

        # 通过 Albedo 匹配物体内部像素，排除抗锯齿边界混合像素
        albedo_valid = arrays['albedo'][valid]
        distances = np.max(np.abs(albedo_valid[:, None, :] - colors[None, :, :]), axis=-1)
        labels = distances.argmin(axis=-1)
        matched = distances.min(axis=-1) < 1e-4
        roughness_valid = arrays['roughness'][valid, 0]

        counts = {}
        for index, obj in enumerate(objects):
            obj_name = obj['name']
            selected = matched & (labels == index)
            count = int(selected.sum())
            counts[obj_name] = count
            stats[obj_name]['interior_samples'] += count

            if count > 0:
                error = float(np.max(np.abs(roughness_valid[selected] - roughness_gt[index])))
                stats[obj_name]['roughness_max_error'] = max(
                    stats[obj_name]['roughness_max_error'],
                    error,
                )
                if error > 1e-4:
                    raise ValueError(f'Roughness AOV mismatch: {camera_id}/{obj_name}')

        per_camera[camera_id] = {
            'foreground_margin_px': margin,
            'material_sample_counts': counts,
        }

        preview_path = dataset.root / 'previews' / f"{frame['id']}.png"
        title = f"{frame['id']} / {frame['split']}"
        camera_tiles.append(make_preview_tile(preview_path, title))

    for item in stats.values():
        if item['interior_samples'] == 0:
            raise ValueError('A configured material is never visible')
    if (lower < -0.7).any() or (upper > 0.7).any():
        raise ValueError('Visible surface lies outside the current initialization box')

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sheet = build_contact_sheet(camera_tiles)
    sheet.save(output / 'camera_contact_sheet.png')

    write_json(
        output / 'scene_audit.json',
        {
            'status': 'PASS',
            'validation': validation,
            'materials': stats,
            'audit_light': audit_light,
            'minimum_foreground_margin_px': minimum_margin,
            'observed_surface_bounds': {'min': lower.tolist(), 'max': upper.tolist()},
            'per_camera': per_camera,
            'scope': (
                'All frames pass dataset validation; intrinsic/material/framing audit uses '
                'first light at every camera. Observed bounds do not prove unseen geometry bounds.'
            ),
        },
    )
    print('SCENE_AUDIT_PASS', output)


if __name__ == '__main__':
    main()

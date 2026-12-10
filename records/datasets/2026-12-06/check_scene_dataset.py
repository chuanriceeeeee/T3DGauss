"""Audit known-material synthetic scenes and create an all-camera contact sheet."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t3dgs.data import Dataset, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    dataset = Dataset(args.dataset)
    validation = dataset.validate()
    cfg = dataset.manifest['generator']['config']
    if 'objects' in cfg:
        objects = cfg['objects']
    else:
        objects = [dict(name='Target', albedo=cfg['albedo'], roughness=cfg['roughness'])]
    colors = np.asarray([o['albedo'] for o in objects])
    roughness = np.asarray([o['roughness'] for o in objects])
    stats = {o['name']: {'interior_samples': 0, 'roughness_max_error': 0.0}
             for o in objects}
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    minimum_margin = cfg['resolution']
    camera_tiles = []
    per_camera = {}
    for camera_id in dataset.manifest['cameras']:
        # Intrinsic AOVs are light-independent; inspect the same light at every camera.
        frame = next(f for f in dataset.frames() if f['camera_id'] == camera_id)
        arrays = dataset.load(frame)
        mask = arrays['mask'][..., 0] > 0
        y, x = np.nonzero(mask)
        margin = int(min(x.min(), y.min(), mask.shape[1] - 1 - x.max(), mask.shape[0] - 1 - y.max()))
        minimum_margin = min(minimum_margin, margin)
        if margin < 1:
            raise ValueError(f'Foreground touches image border: {camera_id}')
        valid = arrays['valid_surface'][..., 0] > 0.5
        positions = arrays['position_ws'][valid]
        lower = np.minimum(lower, positions.min(0))
        upper = np.maximum(upper, positions.max(0))
        distances = np.max(np.abs(arrays['albedo'][valid, None, :] - colors[None]), axis=-1)
        labels = distances.argmin(-1)
        # Exclude mixed-material antialiasing samples from intrinsic checks.
        matched = distances.min(-1) < 1e-4
        counts = {}
        for index, obj in enumerate(objects):
            selected = matched & (labels == index)
            count = int(selected.sum())
            counts[obj['name']] = count
            stats[obj['name']]['interior_samples'] += count
            if count:
                error = float(np.max(np.abs(arrays['roughness'][valid, 0][selected] - roughness[index])))
                stats[obj['name']]['roughness_max_error'] = max(stats[obj['name']]['roughness_max_error'], error)
                if error > 1e-4:
                    raise ValueError(f'Roughness AOV mismatch: {camera_id}/{obj["name"]}')
        per_camera[camera_id] = {'foreground_margin_px': margin, 'material_sample_counts': counts}
        source = dataset.root / 'previews' / (frame['id'] + '.png')
        with Image.open(source) as preview:
            tile = Image.new('RGB', (256, 280), '#202020')
            tile.paste(preview.convert('RGB').resize((256, 256)), (0, 24))
        ImageDraw.Draw(tile).text((6, 6), frame['id'] + ' / ' + frame['split'], fill='white')
        camera_tiles.append(tile)
    if any(s['interior_samples'] == 0 for s in stats.values()):
        raise ValueError('A configured material is never visible')
    if (lower < -0.7).any() or (upper > 0.7).any():
        raise ValueError('Visible surface lies outside the current initialization box')
    columns = min(4, len(camera_tiles))
    sheet = Image.new('RGB', (columns * 256, ((len(camera_tiles) + columns - 1) // columns) * 280))
    for index, tile in enumerate(camera_tiles):
        sheet.paste(tile, ((index % columns) * 256, (index // columns) * 280))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sheet.save(output / 'camera_contact_sheet.png')
    write_json(output / 'scene_audit.json', {
        'status': 'PASS', 'validation': validation, 'materials': stats,
        'audit_light': dataset.frames()[0]['light_id'],
        'minimum_foreground_margin_px': minimum_margin,
        'observed_surface_bounds': {'min': lower.tolist(), 'max': upper.tolist()},
        'per_camera': per_camera,
        'scope': 'All frames pass dataset validation; intrinsic/material/framing audit uses first light at every camera. Observed bounds do not prove unseen geometry bounds.',
    })
    print('SCENE_AUDIT_PASS', output)


if __name__ == '__main__':
    main()

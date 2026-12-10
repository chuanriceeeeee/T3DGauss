"""把高斯资产渲染成图片，或在窗口里调光查看。"""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t3dgs.asset import load_asset
from t3dgs.data import Dataset, write_json
from t3dgs.backend import tensor, camera_from_record, pbr_render

parser = argparse.ArgumentParser()
parser.add_argument('--asset', required=True)
parser.add_argument('--dataset', required=True)
parser.add_argument('--camera', default='c000')
parser.add_argument('--light', default='l000')
parser.add_argument('--direction', type=float, nargs=3)
parser.add_argument('--intensity', type=float, default=1)
parser.add_argument('--output', default='outputs/viewer/render.png')
parser.add_argument('--gui', action='store_true')
parser.add_argument(
    '--gui-smoke',
    action='store_true',
    help='Exercise five views and lighting controls, then save a report and exit',
)
args = parser.parse_args()
if args.gui_smoke:
    args.gui = True

ds = Dataset(args.dataset)
arrays, meta = load_asset(args.asset)
if ds.fingerprint != meta['dataset_sha256']:
    raise ValueError('Dataset/asset mismatch')

geometry = {k: tensor(v) for k, v in arrays.items() if k not in ('albedo', 'roughness')}
albedo, roughness = tensor(arrays['albedo']), tensor(arrays['roughness'])
record = copy.deepcopy(ds.manifest['cameras'][args.camera])
light = copy.deepcopy(ds.manifest['lights'][args.light])
if args.direction is not None:
    d = np.asarray(args.direction)
    length = np.linalg.norm(d)
    if length < 1e-8:
        raise ValueError('Zero light direction')
    light['direction_ws'] = (d / length).tolist()
light['radiance'] = (np.asarray(light['radiance']) * args.intensity).tolist()


def render(camera_record, lighting, view='Beauty'):
    with torch.no_grad():
        out = pbr_render(geometry, albedo, roughness, camera_from_record(camera_record), lighting)
        if view == 'Beauty':
            a = out['rgb'].permute(1, 2, 0).cpu().numpy().clip(0)
            return np.clip(np.where(a <= .0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - .055), 0, 1), out

        feature = out['features']
        if view == 'Albedo':
            a = feature[:3]
        elif view == 'Roughness':
            a = feature[3:4].repeat(3, 1, 1)
        elif view == 'Normal':
            a = (torch.nn.functional.normalize(feature[4:7], dim=0) * .5 + .5) * (out['alpha'] > .01)
        else:
            # 深度图只显示 0 到 4 米，背景保持黑色。
            a = (out['depth_z'] / 4).repeat(3, 1, 1) * (out['alpha'] > .01)
        return a.permute(1, 2, 0).cpu().numpy().clip(0, 1), out

if not args.gui:
    image, out = render(record, light)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((image * 255).astype('uint8')).save(path)
    np.savez_compressed(path.with_suffix('.npz'), rgb=out['rgb'].permute(1, 2, 0).cpu().numpy())
    write_json(path.with_suffix('.json'), {
        'schema_version': '1.0.0',
        'camera': record,
        'light': light,
        'asset': str(Path(args.asset).resolve()),
        'dataset_sha256': ds.fingerprint,
        'display': 'linear_to_sRGB_clamp_0_1',
    })
    print('HEADLESS_VIEWER_PASS', path)
else:
    import dearpygui.dearpygui as dpg

    dpg.create_context()
    w, h = record['width'], record['height']
    initial, _ = render(record, light)
    with dpg.texture_registry():
        dpg.add_raw_texture(w, h, initial.ravel(), format=dpg.mvFormat_Float_rgb, tag='texture')
    with dpg.window(label='Relightable Gaussians', tag='main'):
        dpg.add_text('Pipeline prototype: directional direct light; no shadows/GI. Depth display range 0..4m.')
        dpg.add_combo(['Beauty', 'Albedo', 'Roughness', 'Normal', 'Depth'], default_value='Beauty', tag='view')
        dpg.add_slider_float(label='Light azimuth', min_value=-180, max_value=180, default_value=-45, tag='az')
        dpg.add_slider_float(label='Light elevation', min_value=1, max_value=89, default_value=55, tag='el')
        dpg.add_slider_float(label='Intensity', min_value=0, max_value=3, default_value=1, tag='energy')
        dpg.add_color_edit(label='Light color', default_value=(255, 255, 255, 255), tag='color', no_alpha=True)
        dpg.add_slider_float(label='Camera azimuth', min_value=-180, max_value=180, default_value=0, tag='cam_az')
        dpg.add_image('texture', width=512, height=512)

    dpg.create_viewport(title='T3DGauss Asset Viewer', width=800, height=850)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window('main', True)
    previous = None
    frame_number = 0
    smoke_observations = []
    try:
        while dpg.is_dearpygui_running():
            values = [dpg.get_value(tag) for tag in ('az', 'el', 'energy', 'color', 'cam_az', 'view')]
            key = json.dumps(values)
            # GUI 循环一直在跑，只有输入变了才重新渲染高斯。
            if key != previous:
                az, el = np.radians(values[:2])
                energy = values[2]
                # 颜色控件用 0–255，换算后再乘光强。
                lighting = dict(
                    light,
                    direction_ws=[
                        float(np.cos(az) * np.cos(el)),
                        float(np.sin(az) * np.cos(el)),
                        float(np.sin(el)),
                    ],
                    radiance=(np.asarray(light['radiance']) * np.asarray(values[3][:3]) / 255.0 * energy).tolist(),
                )

                ca = np.radians(values[4])
                ce = np.radians(25)
                pos = 2.6 * np.array([np.cos(ca) * np.cos(ce), np.sin(ca) * np.cos(ce), np.sin(ce)])
                forward = -pos / np.linalg.norm(pos)
                right = np.cross(forward, [0, 0, 1])
                right /= np.linalg.norm(right)
                down = np.cross(forward, right)
                matrix = np.eye(4)
                matrix[:3, :3] = np.stack([right, down, forward], axis=1)
                matrix[:3, 3] = pos
                cam = dict(record, camera_to_world_cv=matrix.tolist())

                image, _ = render(cam, lighting, values[5])
                dpg.set_value('texture', image.ravel())
                if args.gui_smoke:
                    if not np.isfinite(image).all():
                        raise RuntimeError('Nonfinite GUI image')
                    smoke_observations.append({
                        'view': values[5],
                        'radiance': lighting['radiance'],
                        'direction_ws': lighting['direction_ws'],
                        'display_mean': float(image.mean()),
                    })
                    path = Path(args.output)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray((image * 255).astype('uint8')).save(
                        path.with_name(path.stem + '_' + values[5] + '.png')
                    )
                previous = key
            dpg.render_dearpygui_frame()
            frame_number += 1
            if args.gui_smoke:
                for frame, view in ((4, 'Albedo'), (8, 'Roughness'), (12, 'Normal'), (16, 'Depth')):
                    if frame_number == frame:
                        dpg.set_value('view', view)
                if frame_number == 20:
                    dpg.set_value('view', 'Beauty')
                    dpg.set_value('energy', .5)
                    dpg.set_value('az', 45)
                if frame_number >= 24:
                    break
    finally:
        dpg.destroy_context()

    if args.gui_smoke:
        assert {x['view'] for x in smoke_observations} == {'Beauty', 'Albedo', 'Roughness', 'Normal', 'Depth'}
        np.testing.assert_allclose(smoke_observations[0]['radiance'], light['radiance'])
        np.testing.assert_allclose(smoke_observations[-1]['radiance'], np.asarray(light['radiance']) * .5)
        write_json(Path(args.output).with_suffix('.gui-smoke.json'), {
            'status': 'PASS',
            'asset': str(Path(args.asset).resolve()),
            'frames': frame_number,
            'observations': smoke_observations,
        })
        print('GUI_CREATE_UPDATE_CLOSE_PASS')

"""使用 Blender Cycles 批量渲染多视角、多光照合成数据并导出真值 AOV。

用法:
    blender --background --python blender_export.py -- --config <cfg.json> --output <out_dir>
"""

import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='场景配置 JSON 路径')
    parser.add_argument('--output', required=True, help='数据集输出目录')
    return parser.parse_args(sys.argv[sys.argv.index('--') + 1:])


def setup_scene(cfg):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = cfg['samples']
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0

    scene.render.resolution_x = cfg['resolution']
    scene.render.resolution_y = cfg['resolution']
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    scene.render.image_settings.color_depth = '32'
    scene.render.image_settings.exr_codec = 'ZIP'

    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.exposure = 0

    scene.world = bpy.data.worlds.new('BlackWorld')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0

    layer = scene.view_layers[0]
    layer.name = 'ViewLayer'
    layer.use_pass_z = True
    layer.use_pass_normal = True
    for name, kind in [('Albedo', 'COLOR'), ('Roughness', 'VALUE'), ('PositionWS', 'COLOR')]:
        aov = layer.aovs.add()
        aov.name = name
        aov.type = kind
    return scene


def build_objects(cfg):
    if 'objects' in cfg:
        objects_cfg = cfg['objects']
        if not objects_cfg:
            raise ValueError('配置文件中的 objects 列表不能为空')
    else:
        objects_cfg = [{
            'name': 'Target',
            'type': 'uv_sphere',
            'location': [0, 0, 0],
            'radius': cfg['radius'],
            'albedo': cfg['albedo'],
            'roughness': cfg['roughness'],
            'smooth': True,
        }]

    for idx, spec in enumerate(objects_cfg):
        location = tuple(spec.get('location', [0, 0, 0]))
        kind = spec.get('type', 'uv_sphere')
        if kind == 'uv_sphere':
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=48, ring_count=24, radius=spec['radius'], location=location
            )
        elif kind == 'cylinder':
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=48, radius=spec['radius'], depth=spec['depth'], location=location
            )
        elif kind == 'cube':
            bpy.ops.mesh.primitive_cube_add(size=spec['size'], location=location)
        else:
            raise ValueError(f'不支持的几何体类型: {kind}')

        obj = bpy.context.object
        obj.name = spec.get('name', f'Target_{idx}')
        for face in obj.data.polygons:
            face.use_smooth = spec.get('smooth', True)

        mat = bpy.data.materials.new(f'DielectricMat_{idx}')
        mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        bsdf = nodes.get('Principled BSDF')
        bsdf.inputs['Base Color'].default_value = (*spec['albedo'], 1.0)
        bsdf.inputs['Roughness'].default_value = spec['roughness']
        bsdf.inputs['Metallic'].default_value = 0.0

        # 将材质参数和世界位置单独写入 AOV，便于对照 RGB 之外的真值。
        for name in ('Albedo', 'Roughness', 'PositionWS'):
            node = nodes.new('ShaderNodeOutputAOV')
            node.name = name
            node.aov_name = name
            if name == 'Albedo':
                node.inputs['Color'].default_value = (*spec['albedo'], 1.0)
            elif name == 'Roughness':
                node.inputs['Value'].default_value = spec['roughness']
            else:
                geo = nodes.new('ShaderNodeNewGeometry')
                links.new(geo.outputs['Position'], node.inputs['Color'])

        obj.data.materials.append(mat)


def main():
    args = parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    out = Path(args.output).resolve()
    if (out / 'raw_manifest.json').exists():
        raise RuntimeError(f'输出目录已存在数据集: {out}，请更换新目录')
    (out / 'raw').mkdir(parents=True, exist_ok=True)

    scene = setup_scene(cfg)
    build_objects(cfg)

    bpy.ops.object.camera_add()
    camera = bpy.context.object
    scene.camera = camera
    camera.data.type = 'PERSP'
    camera.data.lens = 50
    camera.data.sensor_width = 36
    camera.data.sensor_fit = 'HORIZONTAL'

    bpy.ops.object.light_add(type='SUN')
    sun = bpy.context.object
    sun.data.angle = 0

    manifest = {
        'schema_version': '1.0.0',
        'scene_id': cfg['scene_id'],
        'generator': {
            'blender': bpy.app.version_string,
            'engine': 'CYCLES',
            'device': 'CPU',
            'samples': cfg['samples'],
            'max_bounces': 0,
            'config': cfg,
        },
        'cameras': {},
        'lights': {},
        'frames': [],
    }

    w = cfg['resolution']
    focal = camera.data.lens / camera.data.sensor_width * w

    for cam in cfg['cameras']:
        az = math.radians(cam['azimuth_deg'])
        el = math.radians(cam['elevation_deg'] if 'elevation_deg' in cam else cfg['camera_elevation_deg'])
        pos = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
        camera.location = pos * cfg['camera_radius']
        camera.rotation_euler = (-camera.location).to_track_quat('-Z', 'Y').to_euler()
        bpy.context.view_layer.update()

        manifest['cameras'][cam['id']] = {
            'split': cam['split'],
            'width': w,
            'height': w,
            'K': [[focal, 0, w / 2], [0, focal, w / 2], [0, 0, 1]],
            'camera_to_world_blender': [list(row) for row in camera.matrix_world],
        }

        for light in cfg['lights']:
            direction = Vector(light['direction_ws']).normalized()
            sun.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
            strength = max(light['radiance'])
            sun.data.energy = strength
            sun.data.color = [v / strength for v in light['radiance']] if strength else [1.0, 1.0, 1.0]

            manifest['lights'][light['id']] = {
                'split': light['split'],
                'type': 'directional',
                'direction_ws': list(direction),
                'radiance': light['radiance'],
                'radiance_semantics': 'Blender SUN energy*linear_color; cross-renderer calibration required',
            }

            frame_id = f"{cam['id']}_{light['id']}"
            rel_path = f'raw/{frame_id}.exr'
            scene.render.filepath = str(out / rel_path)
            scene.cycles.seed = cfg['seed']
            bpy.ops.render.render(write_still=True)

            manifest['frames'].append({
                'id': frame_id,
                'camera_id': cam['id'],
                'light_id': light['id'],
                'exr': rel_path,
            })

    bpy.ops.wm.save_as_mainfile(filepath=str(out / 'scene.blend'))
    (out / 'raw_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'数据集导出完成: {out}', flush=True)
    print('BLENDER_EXPORT_PASS', out, flush=True)


if __name__ == '__main__':
    main()

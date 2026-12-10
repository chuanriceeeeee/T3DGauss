"""Run with Blender --background --python this_file -- --config ... --output ..."""
import argparse
import json
import math
from pathlib import Path
import sys
import bpy
from mathutils import Vector

parser = argparse.ArgumentParser()
parser.add_argument('--config', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
cfg = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
out = Path(args.output).resolve()
if (out / 'raw_manifest.json').exists():
    raise RuntimeError('Dataset already exists; choose a new output directory.')
(out / 'raw').mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = cfg['samples']
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 0
scene.render.resolution_x = scene.render.resolution_y = cfg['resolution']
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
    aov.name, aov.type = name, kind

# Do not use cfg.get('objects', [cfg['radius'], ...]): Python evaluates
# that default even when objects exists, breaking the multi-object config.
if 'objects' in cfg:
    objects_cfg = cfg['objects']
    if not objects_cfg:
        raise ValueError('objects must not be empty')
else:
    objects_cfg = [{'name': 'Target', 'type': 'uv_sphere', 'location': [0, 0, 0],
                    'radius': cfg['radius'], 'albedo': cfg['albedo'],
                    'roughness': cfg['roughness'], 'smooth': True}]

for idx, spec in enumerate(objects_cfg):
    location = tuple(spec.get('location', [0, 0, 0]))
    kind = spec.get('type', 'uv_sphere')
    if kind == 'uv_sphere':
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24,
                                           radius=spec['radius'], location=location)
    elif kind == 'cylinder':
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=spec['radius'],
                                          depth=spec['depth'], location=location)
    elif kind == 'cube':
        bpy.ops.mesh.primitive_cube_add(size=spec['size'], location=location)
    else:
        raise ValueError(f'Unsupported object type: {kind}')
    obj = bpy.context.object
    obj.name = spec.get('name', f'Target_{idx}')
    for face in obj.data.polygons:
        face.use_smooth = spec.get('smooth', True)
    mat = bpy.data.materials.new(f'ControlledDielectric_{idx}')
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (*spec['albedo'], 1)
    bsdf.inputs['Roughness'].default_value = spec['roughness']
    bsdf.inputs['Metallic'].default_value = 0
    for name in ('Albedo', 'Roughness', 'PositionWS'):
        node = nodes.new('ShaderNodeOutputAOV')
        node.name = name
        node.aov_name = name
        if name == 'Albedo':
            node.inputs['Color'].default_value = (*spec['albedo'], 1)
        elif name == 'Roughness':
            node.inputs['Value'].default_value = spec['roughness']
        else:
            geo = nodes.new('ShaderNodeNewGeometry')
            links.new(geo.outputs['Position'], node.inputs['Color'])
    obj.data.materials.append(mat)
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
manifest = {'schema_version': '1.0.0', 'scene_id': cfg['scene_id'],
            'generator': {'blender': bpy.app.version_string, 'engine': 'CYCLES', 'device': 'CPU',
                          'samples': cfg['samples'], 'max_bounces': 0, 'config': cfg},
            'cameras': {}, 'lights': {}, 'frames': []}
for cam in cfg['cameras']:
    az = math.radians(cam['azimuth_deg'])
    el = math.radians(cam['elevation_deg'] if 'elevation_deg' in cam else cfg['camera_elevation_deg'])
    camera.location = Vector((math.cos(az)*math.cos(el), math.sin(az)*math.cos(el), math.sin(el))) * cfg['camera_radius']
    camera.rotation_euler = (-camera.location).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.view_layer.update()
    w = cfg['resolution']
    focal = camera.data.lens / camera.data.sensor_width * w
    manifest['cameras'][cam['id']] = {'split': cam['split'], 'width': w, 'height': w,
        'K': [[focal, 0, w/2], [0, focal, w/2], [0, 0, 1]],
        'camera_to_world_blender': [list(row) for row in camera.matrix_world]}
    for light in cfg['lights']:
        direction = Vector(light['direction_ws']).normalized()
        sun.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
        strength = max(light['radiance'])
        sun.data.energy = strength
        sun.data.color = [v/strength for v in light['radiance']]
        manifest['lights'][light['id']] = {'split': light['split'], 'type': 'directional',
            'direction_ws': list(direction), 'radiance': light['radiance'],
            'radiance_semantics': 'Blender SUN energy*linear_color; cross-renderer calibration required'}
        frame_id = cam['id'] + '_' + light['id']
        relative = 'raw/' + frame_id + '.exr'
        scene.render.filepath = str(out / relative)
        scene.cycles.seed = cfg['seed']
        bpy.ops.render.render(write_still=True)
        manifest['frames'].append({'id': frame_id, 'camera_id': cam['id'], 'light_id': light['id'], 'exr': relative})
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'scene.blend'))
(out / 'raw_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print('BLENDER_EXPORT_PASS', out, flush=True)

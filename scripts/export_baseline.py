"""Explicit fixed-light/sRGB adapter for the unmodified baseline data reader."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from plyfile import PlyData,PlyElement
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from t3dgs.data import Dataset,write_json
parser=argparse.ArgumentParser()
parser.add_argument('--dataset',required=True)
parser.add_argument('--output',required=True)
parser.add_argument('--light',default='l000')
args=parser.parse_args()
ds=Dataset(args.dataset);ds.validate()
root=Path(args.output)
if (root/'adapter.json').exists(): raise RuntimeError('Adapter exists; select a new output')
root.mkdir(parents=True,exist_ok=True)
for split in ('train','val','test'):
    frames=[]
    (root/split).mkdir(exist_ok=True)
    for f in ds.frames():
        c=ds.manifest['cameras'][f['camera_id']]
        if c['split']!=split or f['light_id']!=args.light:continue
        d=ds.load(f); alpha=d['mask']
        linear=np.maximum(d['rgb']/np.maximum(alpha,1e-8),0)
        srgb=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
        rgba=np.concatenate([srgb,alpha],axis=-1)
        relative=f'{split}/{f["id"]}'
        Image.fromarray((np.clip(rgba,0,1)*255).astype('uint8')).save(root/(relative+'.png'))
        frames.append({'file_path':relative,'transform_matrix':c['camera_to_world_blender']})
        angle=2*np.arctan(c['width']/(2*c['K'][0][0]))
    if not frames: raise ValueError('Missing adapter split '+split)
    write_json(root/f'transforms_{split}.json',{'camera_angle_x':angle,'frames':frames})
rng=np.random.default_rng(42);count=1024
v=np.empty(count,dtype=[(k,'f4') for k in ('x','y','z','nx','ny','nz')]+[(k,'u1') for k in ('red','green','blue')])
positions=rng.uniform(-.7,.7,(count,3));normals=rng.normal(size=(count,3));normals/=np.linalg.norm(normals,axis=-1,keepdims=True)
for j,k in enumerate(('x','y','z')):v[k]=positions[:,j]
for j,k in enumerate(('nx','ny','nz')):v[k]=normals[:,j]
for k in ('red','green','blue'):v[k]=128
PlyData([PlyElement.describe(v,'vertex')],text=False,byte_order='<').write(str(root/'points3d.ply'))
write_json(root/'adapter.json',{'schema_version':'1.0.0','dataset_sha256':ds.fingerprint,
    'light_id':args.light,'geometry_init':'random_volume_bbox','color':'8-bit sRGB straight alpha; baseline composites in sRGB',
    'purpose':'fixed-light geometry baseline only; canonical material training uses linear NPZ directly'})
print('BASELINE_ADAPTER_PASS',root)

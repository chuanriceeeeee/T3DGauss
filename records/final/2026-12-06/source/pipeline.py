"""CLI entry for canonical data -> geometry -> materials -> portable asset -> evaluation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from t3dgs.data import Dataset,write_json,digest
from t3dgs.asset import save_asset,load_asset
from t3dgs.backend import (GaussianModel,BasicPointCloud,camera_from_record,tensor,rasterize,
    geometry_arrays,pbr_render,masked_l1,ssim,first_order_edge_aware_loss)

parser=argparse.ArgumentParser()
parser.add_argument('command',choices=['validate','geometry','materials','evaluate'])
parser.add_argument('--dataset',required=True)
parser.add_argument('--run',default='outputs/pipeline_smoke')
parser.add_argument('--steps',type=int,default=400)
parser.add_argument('--points',type=int,default=1024)
parser.add_argument('--resume',action='store_true')
parser.add_argument('--smooth',type=float,default=0.0)
parser.add_argument('--fix-roughness',type=float,default=None)
parser.add_argument('--single-light',action='store_true')
args=parser.parse_args()
if args.steps<1 or args.points<4: parser.error('steps>=1 and points>=4 required')
if args.fix_roughness is not None and not (0.05 <= args.fix_roughness <= 1.0):
    parser.error('--fix-roughness must be in [0.05, 1.0]')
dataset=Dataset(args.dataset); report=dataset.validate()
run=Path(args.run).resolve(); run.mkdir(parents=True,exist_ok=True)
if args.command=='validate':
    print(json.dumps(report,indent=2)); sys.exit(0)
torch.manual_seed(42)
manifest=dataset.manifest
cameras={k:camera_from_record(c) for k,c in manifest['cameras'].items()}
training=dataset.frames('train')
cache={f['id']:{k:tensor(v).permute(2,0,1) for k,v in dataset.load(f).items() if k in ('rgb','mask') } for f in training}
metadata={'schema_version':'1.0.0','dataset_sha256':dataset.fingerprint,'scene_id':manifest['scene_id'],
    'seed':42,'backend_commit':'a102f14c7e34b7bd5e421990e6f1593d39ebab83',
    'runtime':{'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name()},
    'implementation_sha256':{str(p.relative_to(Path(__file__).resolve().parents[1])).replace('\\','/'):digest(p)
        for p in [Path(__file__),Path(__file__).resolve().parents[1]/'t3dgs/backend.py']}}
def sample(step,frames):
    return frames[int(np.random.default_rng(42+step).integers(len(frames)))]
def arrays_cpu(geometry):
    return {k:v.detach().cpu().numpy().astype(np.float32) for k,v in geometry.items()}
def checkpoint_save(value,path):
    temp=path.with_suffix('.tmp')
    torch.save(value,temp)
    temp.replace(path)
def image_save(path,linear):
    a=np.maximum(linear,0)
    srgb=np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055)
    Image.fromarray((np.clip(srgb,0,1)*255).astype('uint8')).save(path)

if args.command=='geometry':
    folder=run/'geometry'; folder.mkdir(exist_ok=True)
    ckpt=folder/'checkpoint.pt'
    if ckpt.exists() and not args.resume: raise RuntimeError('Run exists; use --resume or new --run')
    pc=GaussianModel(0)
    rng=np.random.default_rng(42)
    xyz=rng.uniform(-.7,.7,(args.points,3)).astype(np.float32)
    normals=rng.normal(size=xyz.shape).astype(np.float32); normals/=np.linalg.norm(normals,axis=-1,keepdims=True)
    pc.create_from_pcd(BasicPointCloud(xyz,np.full_like(xyz,.3),normals),1.)
    fields=['_xyz','_normal','_scaling','_rotation','_opacity','_shs_dc','_shs_rest']
    start=0; saved=None
    if args.resume:
        saved=torch.load(ckpt,weights_only=True,map_location='cuda')
        if saved['dataset_sha256']!=dataset.fingerprint: raise ValueError('Dataset changed since checkpoint')
        if saved['step']>=args.steps:
            print('GEOMETRY_ALREADY_COMPLETE');sys.exit(0)
        for name in fields: setattr(pc,name,torch.nn.Parameter(saved['parameters'][name]))
        start=saved['step']
    optimizer=torch.optim.Adam([{'params':[getattr(pc,name)],'lr':lr} for name,lr in zip(fields,[.003,.01,.005,.001,.03,.01,.001])])
    if saved: optimizer.load_state_dict(saved['optimizer'])
    light_id=next(k for k,l in manifest['lights'].items() if l['split']=='train')
    frames=[f for f in training if f['light_id']==light_id]
    history=json.loads((folder/'run.json').read_text())['history'] if saved else []
    for step in range(start,args.steps):
        f=sample(step,frames); target=cache[f['id']]
        g={'xyz':pc.get_xyz,'normal_ws':pc.get_normal,'scale':pc.get_scaling,'rotation_wxyz':pc.get_rotation,'opacity':pc.get_opacity}
        out=rasterize(g,cameras[f['camera_id']],sh=pc.get_shs,features=pc.get_normal,backward_geometry=True,pseudo=True)
        color=(out['rgb']-target['rgb']).abs().mean()
        structure=1-ssim(out['rgb'],target['rgb'])
        mask=F.binary_cross_entropy(out['alpha'].clamp(1e-5,1-1e-5),target['mask'])
        normal=(((out['features']-out['pseudo_normal'].detach())**2)*target['mask']).mean()
        loss=.8*color+.2*structure+.1*mask+.01*normal
        optimizer.zero_grad(set_to_none=True); loss.backward()
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite geometry loss')
        optimizer.step()
        if step%50==0 or step==args.steps-1:
            entry={'step':step+1,'loss':loss.item(),'rgb_l1':color.item()};history.append(entry);print(entry,flush=True)
    pc.save_ply(str(folder/'native_raw.ply'))
    np.savez_compressed(folder/'geometry.npz',**arrays_cpu(geometry_arrays(pc)))
    checkpoint_save({'step':args.steps,**metadata,'parameters':{n:getattr(pc,n).detach() for n in fields},'optimizer':optimizer.state_dict()},ckpt)
    write_json(folder/'run.json',{**metadata,'stage':'geometry','geometry_init':'random_volume_bbox',
        'truth_geometry_used':False,'sh_degree':0,'gaussian_count':len(pc.get_xyz),'densification':False,
        'steps':args.steps,'geometry_sha256':digest(folder/'geometry.npz'),'args':vars(args),'history':history})
elif args.command=='materials':
    folder=run/'materials';folder.mkdir(exist_ok=True)
    ckpt=folder/'checkpoint.pt'
    if ckpt.exists() and not args.resume: raise RuntimeError('Run exists; use --resume or new --run')
    provenance=json.loads((run/'geometry/run.json').read_text(encoding='utf-8'))
    if provenance['dataset_sha256']!=dataset.fingerprint: raise ValueError('Geometry/dataset mismatch')
    if digest(run/'geometry/geometry.npz')!=provenance['geometry_sha256']: raise ValueError('Geometry file checksum mismatch')
    with np.load(run/'geometry/geometry.npz',allow_pickle=False) as p: g={k:tensor(p[k]) for k in p.files}
    raw_a=torch.nn.Parameter(torch.zeros_like(g['xyz']));raw_r=torch.nn.Parameter(torch.zeros_like(g['opacity']))
    opt_params=[raw_a] if args.fix_roughness is not None else [raw_a,raw_r]
    param_groups=[{'params':[raw_a],'lr':.025}]
    if args.fix_roughness is None:
        param_groups.append({'params':[raw_r],'lr':.08})
    # Legacy checkpoints used a single group. Restore its original layout and
    # rates when resuming; new runs use separate Albedo/Roughness groups.
    saved_material=torch.load(ckpt,weights_only=True,map_location='cuda') if args.resume else None
    if saved_material is not None:
        groups=saved_material['optimizer']['param_groups']
        indices=[i for group in groups for i in group['params']]
        if indices!=list(range(len(opt_params))): raise ValueError('Incompatible material optimizer layout')
        param_groups=[{**{k:v for k,v in group.items() if k!='params'},
                       'params':[opt_params[i] for i in group['params']]} for group in groups]
    optimizer=torch.optim.Adam(param_groups)
    material_options={'fix_roughness':args.fix_roughness,'single_light':args.single_light}
    mat_frames=training
    if args.single_light:
        light_id=next(k for k,l in manifest['lights'].items() if l['split']=='train')
        mat_frames=[f for f in training if f['light_id']==light_id]
    start=0
    if args.resume:
        saved=saved_material
        if saved['dataset_sha256']!=dataset.fingerprint or saved['geometry_sha256']!=provenance['geometry_sha256']: raise ValueError('Resume provenance mismatch')
        if saved.get('material_options',{'fix_roughness':None,'single_light':False})!=material_options:
            raise ValueError('Material ablation options changed since checkpoint')
        previous_run=json.loads((folder/'run.json').read_text(encoding='utf-8'))
        if previous_run['args'].get('smooth',0.0)!=args.smooth:
            raise ValueError('Smoothing weight changed since checkpoint; use a new run')
        if saved['step']>=args.steps:
            print('MATERIALS_ALREADY_COMPLETE');sys.exit(0)
        with torch.no_grad(): raw_a.copy_(saved['raw_albedo']);raw_r.copy_(saved['raw_roughness'])
        optimizer.load_state_dict(saved['optimizer']);start=saved['step']
    history=json.loads((folder/'run.json').read_text())['history'] if args.resume else []
    for step in range(start,args.steps):
        f=sample(step,mat_frames);target=cache[f['id']]
        a=raw_a.sigmoid()
        r=torch.full_like(g['opacity'],args.fix_roughness) if args.fix_roughness is not None else .05+.95*raw_r.sigmoid()
        out=pbr_render(g,a,r,cameras[f['camera_id']],manifest['lights'][f['light_id']])
        rgb=masked_l1(out['rgb'],target['rgb'],target['mask'])
        # The reference edge weights have 3 RGB channels. Albedo is 3-channel;
        # scalar roughness broadcasts over those weights, but a combined 4-channel
        # tensor cannot. Regularize the two physical attributes separately.
        smooth=(first_order_edge_aware_loss(out['features'][:3]*target['mask'],target['rgb'])
                +first_order_edge_aware_loss(out['features'][3:4]*target['mask'],target['rgb'])) if args.smooth else rgb*0
        loss=rgb+args.smooth*smooth
        optimizer.zero_grad(set_to_none=True);loss.backward()
        if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in opt_params): raise RuntimeError('Nonfinite material loss/gradient')
        optimizer.step()
        if step%50==0 or step==args.steps-1:
            entry={'step':step+1,'loss':loss.item(),'rgb_l1':rgb.item(),'smooth':smooth.item(),
                   'grad_albedo_mean_abs':raw_a.grad.abs().mean().item(),
                   'grad_roughness_mean_abs':raw_r.grad.abs().mean().item() if raw_r.grad is not None else None}
            history.append(entry);print(entry,flush=True)
    export=arrays_cpu(g)
    final_r=np.full_like(export['opacity'],args.fix_roughness) if args.fix_roughness is not None else (.05+.95*raw_r.sigmoid()).detach().cpu().numpy()
    export.update(albedo=raw_a.sigmoid().detach().cpu().numpy(),roughness=final_r)
    save_asset(run/'asset',export,{**metadata,'geometry_sha256':provenance['geometry_sha256'],
        'geometry_init':provenance['geometry_init'],'geometry_steps':provenance['steps'],'material_steps':args.steps,
        'truth_material_supervision':False,'loss':'masked_linear_rgb_l1 + optional_image_edge_aware_smooth'})
    checkpoint_save({'step':args.steps,**metadata,'geometry_sha256':provenance['geometry_sha256'],'material_options':material_options,
        'raw_albedo':raw_a.detach(),'raw_roughness':raw_r.detach(),'optimizer':optimizer.state_dict()},ckpt)
    write_json(folder/'run.json',{**metadata,'args':vars(args),
        'optimizer_groups':[{'parameter_count':len(group['params']),'lr':group['lr']} for group in optimizer.param_groups],
        'history':history})
else:
    arrays,asset_meta=load_asset(run/'asset')
    if asset_meta['dataset_sha256']!=dataset.fingerprint: raise ValueError('Asset/dataset mismatch')
    g={k:tensor(v) for k,v in arrays.items() if k not in ('albedo','roughness')}
    a,r=tensor(arrays['albedo']),tensor(arrays['roughness'])
    folder=run/'evaluation';folder.mkdir(exist_ok=True)
    metrics=defaultdict(list)
    with torch.no_grad():
        for f in dataset.frames():
            if f['split']=='unused':continue
            target=dataset.load(f)
            out=pbr_render(g,a,r,cameras[f['camera_id']],manifest['lights'][f['light_id']])
            pred={k:v.permute(1,2,0).cpu().numpy() for k,v in out.items() if k!='pseudo_normal'}
            rgb=pred['rgb'];mask=target['mask'];den=3*mask.sum()+1e-8
            mae=float((np.abs(rgb-target['rgb'])*mask).sum()/den)
            mse=float((((rgb-target['rgb'])**2)*mask).sum()/den)
            psnr=float(-10*np.log10(max(mse,1e-12)))
            valid=(target['valid_surface'][...,0]>.5)&(pred['alpha'][...,0]>.95)
            item={'frame_id':f['id'],'rgb_mae':mae,'psnr_peak_1':psnr,'material_valid_pixels':int(valid.sum()),
                'material_coverage':float(valid.sum()/max(1,(target['valid_surface']>.5).sum())),
                'albedo_mae':float(np.abs(pred['features'][...,:3][valid]-target['albedo'][valid]).mean()) if valid.any() else None,
                'roughness_mae':float(np.abs(pred['features'][...,3:4][valid]-target['roughness'][valid]).mean()) if valid.any() else None}
            metrics[f['split']].append(item)
            np.savez_compressed(folder/(f['id']+'.npz'),**pred)
            image_save(folder/(f['id']+'_prediction.png'),rgb)
            image_save(folder/(f['id']+'_reference.png'),target['rgb'])
            views=[np.clip(rgb,0,1),np.clip(target['rgb'],0,1),np.clip(np.abs(rgb-target['rgb'])*4,0,1),
                   np.clip(pred['features'][...,:3],0,1),np.repeat(np.clip(pred['features'][...,3:4],0,1),3,-1)]
            Image.fromarray((np.concatenate(views,axis=1)*255).astype('uint8')).save(folder/(f['id']+'_debug.png'))
    def mean_valid(values):
        valid_values=[v for v in values if v is not None]
        return float(np.mean(valid_values)) if valid_values else None

    metric_names=('rgb_mae','psnr_peak_1','albedo_mae','roughness_mae')
    summary={s:{'frames':len(items),**{k:mean_valid(x[k] for x in items) for k in metric_names}} for s,items in metrics.items()}
    write_json(folder/'metrics.json',{**metadata,'summary':summary,'per_frame':metrics,
        'protocol':'foreground linear RGB; fixed peak=1; material maps alpha-normalized; alpha>.95 and interior GT mask'})
    print(json.dumps(summary,indent=2))

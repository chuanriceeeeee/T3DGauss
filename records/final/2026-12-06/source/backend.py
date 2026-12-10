import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]/'external/Relightable3DGaussian'
sys.path.insert(0, str(REPO))
from scene.gaussian_model import GaussianModel
from scene.cameras import Camera
from utils.graphics_utils import BasicPointCloud
from gaussian_renderer.r3dg_rasterization import GaussianRasterizer, GaussianRasterizationSettings
from gaussian_renderer.neilf import GGX_specular
from utils.loss_utils import ssim, first_order_edge_aware_loss

def tensor(array):
    return torch.as_tensor(array, dtype=torch.float32, device='cuda')

def camera_from_record(record):
    c2w = np.asarray(record['camera_to_world_cv'])
    w2c = np.linalg.inv(c2w)
    k = np.asarray(record['K'])
    w,h = record['width'],record['height']
    return Camera(0, w2c[:3,:3].T, w2c[:3,3],
        2*np.arctan(w/(2*k[0,0])),2*np.arctan(h/(2*k[1,1])),
        k[0,0],k[1,1],k[0,2],k[1,2],None,'canonical',0,width=w,height=h)

def geometry_arrays(pc):
    return {k: v.detach() for k,v in dict(xyz=pc.get_xyz,scale=pc.get_scaling,
        rotation_wxyz=pc.get_rotation,opacity=pc.get_opacity,normal_ws=pc.get_normal).items()}

def rasterize(geometry,camera,colors=None,sh=None,features=None,backward_geometry=False,pseudo=False):
    settings = GaussianRasterizationSettings(camera.image_height,camera.image_width,
        np.tan(camera.FoVx/2),np.tan(camera.FoVy/2),camera.cx,camera.cy,
        torch.zeros(3,device='cuda'),1.,camera.world_view_transform,camera.full_proj_transform,
        0,camera.camera_center,False,backward_geometry,pseudo,False)
    g = geometry
    # Store normalized camera-Z explicitly instead of assuming the backend's
    # auxiliary depth output has the same compositing semantics.
    z=(torch.cat([g['xyz'],torch.ones_like(g['xyz'][:,:1])],dim=-1) @ camera.world_view_transform)[:,2:3]
    features=torch.cat([features if features is not None else z[:,:0],z],dim=-1)
    out = GaussianRasterizer(settings)(means3D=g['xyz'],means2D=torch.zeros_like(g['xyz'],requires_grad=True),
        opacities=g['opacity'],scales=g['scale'],rotations=g['rotation_wxyz'],
        colors_precomp=colors,shs=sh,features=features)
    normalized=out[5]/out[3].clamp_min(1e-6)
    return {'rgb':out[2], 'alpha':out[3], 'depth_z':normalized[-1:],
            'features':normalized[:-1], 'pseudo_normal':out[6]}

def shade(geometry,albedo,roughness,camera,light):
    n = F.normalize(geometry['normal_ws'],dim=-1)
    l = tensor(light['direction_ws'])[None].expand_as(n)
    v = F.normalize(camera.camera_center[None]-geometry['xyz'],dim=-1)
    specular = GGX_specular(n,v,l[:,None],roughness,.04)[:,0]
    return (albedo/np.pi+specular)*tensor(light['radiance'])[None]*(n*l).sum(-1,keepdim=True).clamp_min(0)

def pbr_render(geometry,albedo,roughness,camera,light):
    features = torch.cat([albedo,roughness,F.normalize(geometry['normal_ws'],dim=-1)],dim=-1)
    return rasterize(geometry,camera,colors=shade(geometry,albedo,roughness,camera,light),features=features)

def masked_l1(pred,target,mask):
    return ((pred-target).abs()*mask).sum()/(3*mask.sum()+1e-8)

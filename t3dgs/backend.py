"""把项目的相机和材质参数接到 Relightable3DGaussian 光栅化器。"""
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

R3DG_REPO = Path(__file__).resolve().parents[1] / 'external/Relightable3DGaussian'
sys.path.insert(0, str(R3DG_REPO))

from gaussian_renderer.neilf import GGX_specular
from gaussian_renderer.r3dg_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.loss_utils import first_order_edge_aware_loss, ssim


def tensor(array):
    return torch.as_tensor(array, dtype=torch.float32, device='cuda')


def camera_from_record(record):
    c2w = np.asarray(record['camera_to_world_cv'])
    w2c = np.linalg.inv(c2w)
    intrinsics = np.asarray(record['K'])
    width = record['width']
    height = record['height']

    fov_x = 2.0 * np.arctan(width / (2.0 * intrinsics[0, 0]))
    fov_y = 2.0 * np.arctan(height / (2.0 * intrinsics[1, 1]))
    # 上游 Camera 接收转置后的旋转矩阵，平移仍用 w2c 的最后一列。
    return Camera(
        0,
        w2c[:3, :3].T,
        w2c[:3, 3],
        fov_x,
        fov_y,
        intrinsics[0, 0],
        intrinsics[1, 1],
        intrinsics[0, 2],
        intrinsics[1, 2],
        None,
        'canonical',
        0,
        width=width,
        height=height,
    )


def geometry_arrays(pc):
    return {
        'xyz': pc.get_xyz.detach(),
        'scale': pc.get_scaling.detach(),
        'rotation_wxyz': pc.get_rotation.detach(),
        'opacity': pc.get_opacity.detach(),
        'normal_ws': pc.get_normal.detach(),
    }


def rasterize(
    geometry,
    camera,
    colors=None,
    sh=None,
    features=None,
    backward_geometry=False,
    pseudo=False,
):
    settings = GaussianRasterizationSettings(
        camera.image_height,
        camera.image_width,
        np.tan(camera.FoVx / 2.0),
        np.tan(camera.FoVy / 2.0),
        camera.cx,
        camera.cy,
        torch.zeros(3, device='cuda'),
        1.0,
        camera.world_view_transform,
        camera.full_proj_transform,
        0,
        camera.camera_center,
        False,
        backward_geometry,
        pseudo,
        False,
    )

    # 把相机空间 Z 当作一个特征通道，让深度和材质按同样的 alpha 权重合成。
    xyz = geometry['xyz']
    xyz_homo = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=-1)
    cam_z = (xyz_homo @ camera.world_view_transform)[:, 2:3]

    if features is not None:
        packed_features = torch.cat([features, cam_z], dim=-1)
    else:
        packed_features = cam_z.contiguous()

    means_2d = torch.zeros_like(xyz, requires_grad=True)
    out = GaussianRasterizer(settings)(
        means3D=xyz,
        means2D=means_2d,
        opacities=geometry['opacity'],
        scales=geometry['scale'],
        rotations=geometry['rotation_wxyz'],
        colors_precomp=colors,
        shs=sh,
        features=packed_features,
    )

    alpha = out[3]
    normalized_feat = out[5] / alpha.clamp_min(1e-6)
    return {
        'rgb': out[2],
        'alpha': alpha,
        'depth_z': normalized_feat[-1:],
        'features': normalized_feat[:-1],
        'pseudo_normal': out[6],
    }


def shade(geometry, albedo, roughness, camera, light):
    normal = F.normalize(geometry['normal_ws'], dim=-1)
    light_dir = tensor(light['direction_ws'])[None].expand_as(normal)
    view_dir = F.normalize(camera.camera_center[None] - geometry['xyz'], dim=-1)

    # 这里用固定 F0 的电介质材质，只计算方向光的直接照明。
    specular = GGX_specular(normal, view_dir, light_dir[:, None], roughness, 0.04)[:, 0]
    radiance = tensor(light['radiance'])[None]
    ndotl = (normal * light_dir).sum(dim=-1, keepdim=True).clamp_min(0.0)
    return (albedo / np.pi + specular) * radiance * ndotl


def pbr_render(geometry, albedo, roughness, camera, light):
    unit_normal = F.normalize(geometry['normal_ws'], dim=-1)
    features = torch.cat([albedo, roughness, unit_normal], dim=-1)
    shaded_rgb = shade(geometry, albedo, roughness, camera, light)
    return rasterize(geometry, camera, colors=shaded_rgb, features=features)


def masked_l1(pred, target, mask):
    return ((pred - target).abs() * mask).sum() / (3.0 * mask.sum() + 1e-8)

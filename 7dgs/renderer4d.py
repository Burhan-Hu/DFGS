"""Renderer for the 4D(+direction) model: python-side conditioning (official
compute_cov3D_python path) + the standard 3DGS rasterizer."""

import torch
import torch.nn.functional as F

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from model4d import eval_shfs_4d
from utils import strip_symmetric


def render(camera, pc, bg_color, scaling_modifier=1.0, override_t=None):
    t = override_t if override_t is not None else camera.timestamp

    view_dirs = F.normalize(camera.camera_center[None] - pc._xyz.detach(), dim=-1)
    mu_cond, cov3, f_temp, f_dir = pc.condition(t, view_dirs)
    alpha = pc.get_opacity * f_temp
    if f_dir is not None:
        alpha = alpha * f_dir

    screenspace = torch.zeros_like(mu_cond, requires_grad=True) + 0
    if screenspace.requires_grad:
        screenspace.retain_grad()

    settings = GaussianRasterizationSettings(
        image_height=int(camera.image_height),
        image_width=int(camera.image_width),
        tanfovx=camera.tanfovx,
        tanfovy=camera.tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=camera.world_view_transform,
        projmatrix=camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=camera.camera_center,
        prefiltered=False,
        debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=settings)

    shs_view = pc.get_features().transpose(1, 2).reshape(-1, 3, pc.get_features().shape[1])
    dir_pp = (mu_cond - camera.camera_center[None]).detach()
    dir_pp = dir_pp / dir_pp.norm(dim=1, keepdim=True).clamp(min=1e-12)
    dir_t = (pc._t - t).detach()
    l = pc.time_duration[1] - pc.time_duration[0]
    colors = torch.clamp_min(
        eval_shfs_4d(pc.active_sh_degree, pc.active_sh_degree_t, shs_view, dir_pp, dir_t, l) + 0.5, 0.0
    )
    outputs = rasterizer(
        means3D=mu_cond,
        means2D=screenspace,
        shs=None,
        colors_precomp=colors,
        opacities=alpha,
        scales=None,
        rotations=None,
        cov3D_precomp=strip_symmetric(cov3),
    )
    return {
        "render": outputs[0],
        "viewspace_points": screenspace,
        "visibility_filter": outputs[1] > 0,
        "radii": outputs[1],
        "f_temp": f_temp,
    }

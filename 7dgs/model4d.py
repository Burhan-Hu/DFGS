"""4D Gaussian model: faithful port of the official Wu et al. 4DGS
(fudan-zvg/4d-gaussian-splatting) with the 7DGS directional modulation on top.

Parameterisation (official 4DGS):
  _xyz        (N,3)  spatial mean
  _t          (N,1)  temporal mean, init U(-0.1, 1.1) * duration
  _scaling    (N,3)  log spatial scales (kNN init)
  _scaling_t  (N,1)  log temporal scale, init log(duration/5)
  _rotation   (N,4)  quaternion l of the 4D rotation (identity init)
  _rotation_r (N,4)  quaternion r of the 4D rotation (identity init)
  Sigma4 = R4 diag(s_xyzt^2) R4^T; conditioning on t (Schur complement) gives
  the rendered 3D Gaussian and the temporal marginal modulates the opacity.

7DGS additions (paper sec. 4.1/4.2):
  _mu_d       (N,3)  directional mean (normalised on use)
  _scaling_d  (N,3)  log directional scales (init 0)
  f_dir = exp(-0.5 * lambda_d * (d-mu_d)^T Sigma_d^{-1} (d-mu_d)), Sigma_d diag.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import C0, RGB2SH, get_expon_lr_func, inverse_sigmoid, knn_mean_dist2


def eval_sh(deg, sh, dirs):
    """Standard 3D SH evaluation, sh (N, C, 16)."""
    C1 = 0.4886025119029199
    C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
          -1.0925484305920792, 0.5462742152960396]
    C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
          0.3731763325901154, -0.4570457994644658, 1.445305721320277,
          -0.5900435899266435]
    result = C0 * sh[..., 0]
    if deg > 0:
        x, y, z = dirs[..., 0:1], dirs[..., 1:2], dirs[..., 2:3]
        result = result - C1 * y * sh[..., 1] + C1 * z * sh[..., 2] - C1 * x * sh[..., 3]
    if deg > 1:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        result = (result + C2[0] * xy * sh[..., 4] + C2[1] * yz * sh[..., 5]
                  + C2[2] * (2.0 * zz - xx - yy) * sh[..., 6] + C2[3] * xz * sh[..., 7]
                  + C2[4] * (xx - yy) * sh[..., 8])
    if deg > 2:
        result = (result + C3[0] * y * (3 * xx - yy) * sh[..., 9]
                  + C3[1] * xy * z * sh[..., 10]
                  + C3[2] * y * (4 * zz - xx - yy) * sh[..., 11]
                  + C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[..., 12]
                  + C3[4] * x * (4 * zz - xx - yy) * sh[..., 13]
                  + C3[5] * z * (xx - yy) * sh[..., 14]
                  + C3[6] * x * (xx - 3 * yy) * sh[..., 15])
    return result


def eval_shfs_4d(deg, deg_t, sh, dirs, dirs_t, l=1.0):
    """4D spherical harmonics (official eval_shfs_4d): base 3D SH plus
    cos(2 pi k t / l) modulated copies, k = 1..deg_t."""
    result = eval_sh(deg, sh[..., :16], dirs)
    n_base = 16
    for k in range(1, deg_t + 1):
        tk = torch.cos(2 * torch.pi * k * dirs_t / l)
        # the temporal blocks reuse the same SH basis (deg 3 block layout)
        result = result + tk * eval_sh(3 if deg > 2 else deg, sh[..., k * n_base:(k + 1) * n_base], dirs)
    return result


def build_rotation_4d(l: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Two quaternions -> 4D rotation (official build_rotation_4d)."""
    q_l = l / torch.norm(l, dim=-1, keepdim=True).clamp(min=1e-12)
    q_r = r / torch.norm(r, dim=-1, keepdim=True).clamp(min=1e-12)
    a, b, c, d = q_l.unbind(-1)
    p, q, rr, s = q_r.unbind(-1)
    M_l = torch.stack([a, -b, -c, -d, b, a, -d, c, c, d, a, -b, d, -c, b, a]).view(4, 4, -1).permute(2, 0, 1)
    M_r = torch.stack([p, q, rr, s, -q, p, -s, rr, -rr, s, p, -q, -s, -rr, q, p]).view(4, 4, -1).permute(2, 0, 1)
    return (M_l @ M_r).flip(1, 2)




def _mlp(cin, hidden, cout):
    return nn.Sequential(nn.Linear(cin, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, cout))


class AGR(nn.Module):
    """Adaptive Gaussian Refinement (paper sec. 4.3, eqs. 18-19).

    f = mu_p (+) mu_t (+) mu_d (+) gamma(t),  gamma: K=10 sin/cos pairs.
    Two-layer MLPs (Cin x 64 x Cout) predict residuals for the key Gaussian
    parameters; zero-initialised so training starts from the identity.
    """

    def __init__(self, hidden_dim=64, num_time_freqs=10):
        super().__init__()
        self.num_time_freqs = num_time_freqs
        cin = 3 + 1 + 3 + 2 * num_time_freqs  # 27
        self.phi_p = _mlp(cin, hidden_dim, 3)
        self.phi_t = _mlp(cin, hidden_dim, 1)
        self.phi_d = _mlp(cin, hidden_dim, 3)
        self.phi_s = _mlp(cin, hidden_dim, 4)  # log-scales (xyz, t)
        for mod in (self.phi_p, self.phi_t, self.phi_d, self.phi_s):
            nn.init.zeros_(mod[-1].weight)
            nn.init.zeros_(mod[-1].bias)

    def forward(self, mu_p, mu_t, mu_d, t):
        n = mu_p.shape[0]
        t_col = torch.as_tensor(t, device=mu_p.device, dtype=mu_p.dtype).reshape(1, 1).expand(n, 1)
        freq = torch.tensor(
            [2.0 ** k * math.pi for k in range(self.num_time_freqs)],
            device=mu_p.device, dtype=mu_p.dtype,
        )
        ang = t_col * freq.view(1, -1)
        gamma = torch.stack([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(-2)  # (N, 2K)
        f = torch.cat([mu_p, mu_t.reshape(n, 1), mu_d.reshape(n, 3), gamma], dim=-1)
        return self.phi_p(f), self.phi_t(f), self.phi_d(f), self.phi_s(f)


class Gaussian4D:
    PARAM_NAMES = [
        "_xyz", "_t", "_scaling", "_scaling_t", "_rotation", "_rotation_r",
        "_opacity", "_f_dc", "_f_rest", "_mu_d", "_scaling_d", "_pd", "_td",
    ]

    def __init__(self, sh_degree=3, sh_degree_t=2, time_duration=(0.0, 1.0), lambda_d=0.05,
                 lambda_t=1.0, use_direction=True, use_agr=False, init_scale_t=None, device="cuda"):
        self.max_sh_degree = sh_degree
        self.active_sh_degree = 0
        self.max_sh_degree_t = sh_degree_t
        self.active_sh_degree_t = 0
        self.device = device
        self.time_duration = time_duration
        self.use_direction = use_direction
        self.use_agr = use_agr
        self.init_scale_t = init_scale_t  # None -> duration/5 (official default)
        self.lambda_t = lambda_t  # paper sec. 5.1: 0.05 for D-NeRF
        self.agr = AGR().to(device) if use_agr else None
        self._lambda_d = torch.tensor(math.log(max(lambda_d, 1e-12)), device=device)

        for name in self.PARAM_NAMES:
            setattr(self, name, torch.empty(0, device=device))

        self.spatial_lr_scale = 1.0
        self.optimizer = None
        self._xyz_sched = None

        self.max_radii2D = torch.empty(0, device=device)
        self.xyz_gradient_accum = torch.empty(0, device=device)
        self.t_gradient_accum = torch.empty(0, device=device)
        self.denom = torch.empty(0, device=device)

    # ------------------------------------------------------------------
    @property
    def num_points(self):
        return self._xyz.shape[0]

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity)

    # scale caps: a spatial sigma above ~1 is pruned by the world-size rule
    # anyway (0.1 * extent), and a temporal sigma beyond the sequence length is
    # meaningless; uncapped exp() lets fast scenes spike to radii that overflow
    # the rasterizer's binning buffers (illegal memory access)
    SCALE_MAX = 1.0
    SCALE_T_MAX = 2.0
    # bounds of the directional blocks (paper eq. 13/14). Sigma_pd shifts the
    # position with the view direction; keep it small so the direction channel
    # starts as a strict no-op on top of the verified (p, t) core.
    PD_BOUND = 0.5
    TD_BOUND = 0.3

    @property
    def get_scaling(self):
        return torch.exp(self._scaling.clamp(max=math.log(self.SCALE_MAX)))

    @property
    def get_scaling_t(self):
        return torch.exp(self._scaling_t.clamp(max=math.log(self.SCALE_T_MAX)))

    def get_lambda_d(self):
        return torch.exp(self._lambda_d)

    # ------------------------------------------------------------------
    # conditioning (official build_covariance_from_scaling_rotation_4d)
    # ------------------------------------------------------------------
    def condition(self, timestamp, view_dirs=None):
        """Full 7D conditional slicing (paper eq. 12-14).

        (p, t) part comes from the 4D RS factor; the directional blocks
        Sigma_pd (3x3, bounded) and Sigma_td (3,) couple the view direction
        into the same conditioning. With _pd = _td = 0 this reduces exactly to
        the plain 4DGS conditioning.
        """
        xyz, tmean = self._xyz, self._t
        sc, sc_t = self._scaling, self._scaling_t
        mu_d_base = F.normalize(self._mu_d, dim=-1)
        if self.use_agr and self.agr is not None:
            d_p, d_t, d_d, d_s = self.agr(xyz, tmean, mu_d_base, timestamp)
            xyz = xyz + d_p
            tmean = tmean + d_t
            mu_d_base = F.normalize(mu_d_base + d_d, dim=-1)
            sc = sc + d_s[:, :3]
            sc_t = sc_t + d_s[:, 3:4]

        s = torch.cat([torch.exp(sc.clamp(max=math.log(self.SCALE_MAX))),
                       torch.exp(sc_t.clamp(max=math.log(self.SCALE_T_MAX)))], dim=1)  # (N,4)
        R4 = build_rotation_4d(self._rotation, self._rotation_r)
        L4 = R4 @ torch.diag_embed(s)
        S4 = L4 @ L4.transpose(-1, -2)
        cov_p = S4[:, :3, :3]
        cov_pt = S4[:, :3, 3]  # (N,3)
        cov_t = S4[:, 3, 3].unsqueeze(1).clamp(min=1e-12)  # (N,1)
        dt = timestamp - tmean  # (N,1)

        if self.use_direction and view_dirs is not None:
            dd = view_dirs - mu_d_base  # (N,3)
            cov_pd = torch.tanh(self._pd) * self.PD_BOUND  # (N,3,3)
            cov_td = torch.tanh(self._td) * self.TD_BOUND  # (N,3)
            sig_d = torch.exp(2.0 * self._scaling_d)  # (N,3)
            # Sigma_(t,d) = [[Sigma_t, Sigma_td],[Sigma_td^T, Sigma_d]] (N,4,4)
            S_td = torch.zeros((self.num_points, 4, 4), device=self.device)
            S_td[:, 0, 0] = cov_t.squeeze(1)
            S_td[:, 0, 1:] = cov_td
            S_td[:, 1:, 0] = cov_td
            S_td[:, 1:, 1:] = torch.diag_embed(sig_d)
            S_td[:, 1:, 1:] += 1e-6 * torch.eye(3, device=self.device)
            cov_p_td = torch.cat([cov_pt.unsqueeze(-1), cov_pd], dim=-1)  # (N,3,4)
            delta = torch.cat([dt, dd], dim=-1)  # (N,4)
            A = torch.linalg.solve(S_td, cov_p_td.transpose(-1, -2)).transpose(-1, -2)  # (N,3,4)
            mu_cond = xyz + (A @ delta.unsqueeze(-1)).squeeze(-1)
            cov3 = cov_p - A @ cov_p_td.transpose(-1, -2)
            cov3 = 0.5 * (cov3 + cov3.transpose(-1, -2))
            # PSD guard: Gershgorin lower bound shift
            dg = torch.diagonal(cov3, dim1=-2, dim2=-1)
            off = cov3.abs().sum(-1) - dg.abs()
            shift = (-(dg - off)).clamp(min=0.0) + 1e-9
            cov3 = cov3 + shift.unsqueeze(-1) * torch.eye(3, device=self.device)
            cov3 = torch.nan_to_num(cov3, nan=0.0, posinf=0.0, neginf=0.0)
            f_temp = torch.exp(-0.5 * self.lambda_t * dt * dt / cov_t)
            quad = (dd * dd / sig_d).sum(-1, keepdim=True)
            f_dir = torch.exp(-0.5 * self.get_lambda_d() * quad)
            return mu_cond, cov3, f_temp, f_dir

        # (p, t)-only fast path (direction disabled)
        cov3 = cov_p - cov_pt.unsqueeze(-1) @ cov_pt.unsqueeze(-2) / cov_t.unsqueeze(-1)
        cov3 = torch.nan_to_num(cov3, nan=0.0, posinf=0.0, neginf=0.0)
        mean_offset = (cov_pt / cov_t) * dt
        mu_cond = xyz + mean_offset
        f_temp = torch.exp(-0.5 * self.lambda_t * dt * dt / cov_t)
        return mu_cond, cov3, f_temp, None

    # ------------------------------------------------------------------
    def create_from_pcd(self, points, colors, spatial_lr_scale):
        dev = self.device
        self.spatial_lr_scale = spatial_lr_scale
        pts = torch.tensor(points, dtype=torch.float32, device=dev)
        n = pts.shape[0]
        t0, t1 = self.time_duration

        dist2 = torch.clamp_min(knn_mean_dist2(pts), 1e-7)
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
        times = (torch.rand((n, 1), device=dev) * 1.2 - 0.1) * (t1 - t0) + t0
        s_t0 = self.init_scale_t if self.init_scale_t is not None else (t1 - t0) / 5.0
        scales_t = torch.log(torch.tensor(float(s_t0), device=dev)).repeat(n, 1)

        rots = torch.zeros((n, 4), device=dev)
        rots[:, 0] = 1.0
        rots_r = torch.zeros((n, 4), device=dev)
        rots_r[:, 0] = 1.0

        fused = RGB2SH(torch.tensor(colors, dtype=torch.float32, device=dev).clamp(0, 1))
        n_sh = (self.max_sh_degree + 1) ** 2 * (self.max_sh_degree_t + 1)
        feats = torch.zeros((n, 3, n_sh), device=dev)
        feats[:, :, 0] = fused

        self._xyz = nn.Parameter(pts.requires_grad_(True))
        self._t = nn.Parameter(times.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._scaling_t = nn.Parameter(scales_t.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._rotation_r = nn.Parameter(rots_r.requires_grad_(True))
        self._opacity = nn.Parameter(
            inverse_sigmoid(0.1 * torch.ones((n, 1), device=dev)).requires_grad_(True)
        )
        self._f_dc = nn.Parameter(feats[:, :, :1].transpose(1, 2).contiguous().requires_grad_(True))
        self._f_rest = nn.Parameter(feats[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._mu_d = nn.Parameter(F.normalize(torch.randn((n, 3), device=dev), dim=-1).requires_grad_(True))
        self._scaling_d = nn.Parameter(torch.zeros((n, 3), device=dev).requires_grad_(True))
        self._pd = nn.Parameter(torch.zeros((n, 3, 3), device=dev).requires_grad_(True))
        self._td = nn.Parameter(torch.zeros((n, 3), device=dev).requires_grad_(True))

        self.max_radii2D = torch.zeros(n, device=dev)
        self.xyz_gradient_accum = torch.zeros((n, 1), device=dev)
        self.t_gradient_accum = torch.zeros((n, 1), device=dev)
        self.denom = torch.zeros((n, 1), device=dev)

    def training_setup(self, opt):
        groups = [
            {"params": [self._xyz], "lr": opt.position_lr_init * self.spatial_lr_scale, "name": "_xyz"},
            {"params": [self._t], "lr": opt.position_lr_init * self.spatial_lr_scale, "name": "_t"},
            {"params": [self._f_dc], "lr": opt.feature_lr, "name": "_f_dc"},
            {"params": [self._f_rest], "lr": opt.feature_lr / 20.0, "name": "_f_rest"},
            {"params": [self._opacity], "lr": opt.opacity_lr, "name": "_opacity"},
            {"params": [self._scaling], "lr": opt.scaling_lr, "name": "_scaling"},
            {"params": [self._scaling_t], "lr": opt.scaling_lr, "name": "_scaling_t"},
            {"params": [self._rotation], "lr": opt.rotation_lr, "name": "_rotation"},
            {"params": [self._rotation_r], "lr": opt.rotation_lr, "name": "_rotation_r"},
            {"params": [self._mu_d], "lr": opt.means_d_lr, "name": "_mu_d"},
            {"params": [self._scaling_d], "lr": opt.cov_diag_lr, "name": "_scaling_d"},
            {"params": [self._pd], "lr": opt.rotation_lr * 10.0, "name": "_pd"},
            {"params": [self._td], "lr": opt.rotation_lr * 10.0, "name": "_td"},
        ]
        if self.agr is not None:
            groups.append({"params": list(self.agr.parameters()), "lr": opt.agr_lr, "name": "agr"})
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
        self.set_agr_trainable(False)
        self._xyz_sched = get_expon_lr_func(
            lr_init=opt.position_lr_init * self.spatial_lr_scale,
            lr_final=opt.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult=opt.position_lr_delay_mult,
            max_steps=opt.position_lr_max_steps,
        )

    def oneup_sh(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1
        elif self.active_sh_degree_t < self.max_sh_degree_t:
            self.active_sh_degree_t += 1

    def get_features(self):
        return torch.cat((self._f_dc, self._f_rest), dim=1)

    def set_agr_trainable(self, flag):
        if self.agr is not None:
            for p in self.agr.parameters():
                p.requires_grad_(flag)

    def update_lr(self, iteration):
        for g in self.optimizer.param_groups:
            if g["name"] == "_xyz":
                g["lr"] = self._xyz_sched(iteration)

    # ------------------------------------------------------------------
    # densification (official semantics)
    # ------------------------------------------------------------------
    def add_stats(self, viewspace_points, visibility):
        if viewspace_points.grad is None:
            return
        self.xyz_gradient_accum[visibility] += torch.norm(
            viewspace_points.grad[visibility, :2], dim=-1, keepdim=True
        )
        self.denom[visibility] += 1

    def _group(self, name):
        for g in self.optimizer.param_groups:
            if g["name"] == name:
                return g
        return None

    def _swap(self, name, tensor, zero_state=False):
        g = self._group(name)
        old = g["params"][0]
        new_p = nn.Parameter(tensor.detach().requires_grad_(True))
        state = self.optimizer.state.get(old, None)
        if state is not None:
            del self.optimizer.state[old]
            if zero_state:
                state = {k: (torch.zeros_like(tensor) if torch.is_tensor(v) and v.dim() > 0 else v)
                         for k, v in state.items()}
            self.optimizer.state[new_p] = state
        g["params"] = [new_p]
        setattr(self, name, new_p)

    def _append(self, new):
        for name in self.PARAM_NAMES:
            g = self._group(name)
            old = g["params"][0]
            state = self.optimizer.state.get(old, None)
            tensor = torch.cat([old.detach(), new[name].detach()], dim=0)
            if state is not None:
                for k, v in state.items():
                    if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == old.shape[0]:
                        pad = torch.zeros((new[name].shape[0], *v.shape[1:]), device=v.device, dtype=v.dtype)
                        state[k] = torch.cat([v, pad], dim=0)
            self._swap(name, tensor)
        # official: all densification buffers restart from zero
        n = self.num_points
        self.max_radii2D = torch.zeros(n, device=self.device)
        self.xyz_gradient_accum = torch.zeros((n, 1), device=self.device)
        self.t_gradient_accum = torch.zeros((n, 1), device=self.device)
        self.denom = torch.zeros((n, 1), device=self.device)

    def _prune(self, mask):
        keep = ~mask
        for name in self.PARAM_NAMES:
            g = self._group(name)
            old = g["params"][0]
            state = self.optimizer.state.get(old, None)
            if state is not None:
                for k, v in state.items():
                    if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == old.shape[0]:
                        state[k] = v[keep]
            self._swap(name, old.detach()[keep])
        self.max_radii2D = self.max_radii2D[keep]
        self.xyz_gradient_accum = self.xyz_gradient_accum[keep]
        self.t_gradient_accum = self.t_gradient_accum[keep]
        self.denom = self.denom[keep]

    def densify_and_prune(self, opt, extent, radii, visibility, split_N=2):
        grads = self.xyz_gradient_accum / self.denom.clamp(min=1)
        grads[grads.isnan()] = 0.0
        n0 = self.num_points

        selected = grads.squeeze(-1) >= opt.densify_grad_threshold
        large = self.get_scaling.max(dim=1).values > opt.percent_dense * extent

        split_mask = selected & large
        clone_mask = selected & ~large

        # ---- 7D split rule (paper sec. 4.4) ----
        # split when |Sigma_pt| > 0.05 * extent AND sigma_t > 0.25 (normalised
        # time). Self-limiting: children get sigma_t / 1.6 < 0.25 and no longer
        # qualify, so each Gaussian is temporally subdivided at most ~1-2 times.
        n_dyn = 0
        if getattr(opt, "dyn_split", True):
            s4 = torch.cat([self.get_scaling, self.get_scaling_t], dim=1)
            R4 = build_rotation_4d(self._rotation, self._rotation_r)
            L4 = R4 @ torch.diag_embed(s4)
            S4 = L4 @ L4.transpose(-1, -2)
            corr = S4[:, :3, 3].norm(dim=-1)  # |Sigma_pt|
            std_t = S4[:, 3, 3].clamp(min=1e-12).sqrt()
            dyn = (corr > opt.dyn_corr_thresh * extent) & (std_t > opt.dyn_temporal_thresh)
            dyn = dyn & (self.denom.squeeze(-1) > 0)  # visible in this window
            dyn = dyn & ~split_mask  # already being split
            n_dyn = int(dyn.sum())
            split_mask = split_mask | dyn

        if clone_mask.any():
            new = {n: getattr(self, n).detach()[clone_mask] for n in self.PARAM_NAMES}
            self._append(new)

        if split_mask.any():
            idx = torch.nonzero(split_mask, as_tuple=False).squeeze(-1)
            m = idx.numel()
            stds = torch.cat([self.get_scaling, self.get_scaling_t], dim=1)[idx].repeat(split_N, 1)
            samples = torch.randn((split_N * m, 4), device=self.device) * stds
            R4 = build_rotation_4d(self._rotation[idx], self._rotation_r[idx]).repeat(split_N, 1, 1)
            xyzt = torch.cat([self._xyz, self._t], dim=1)[idx].repeat(split_N, 1)
            new_xyzt = torch.bmm(R4, samples.unsqueeze(-1)).squeeze(-1) + xyzt
            rep = lambda x: x[idx].repeat(split_N, *([1] * (x.dim() - 1)))  # noqa: E731
            new = {
                "_xyz": new_xyzt[:, :3],
                "_t": new_xyzt[:, 3:4],
                "_scaling": rep(self._scaling) - math.log(0.8 * split_N),
                "_scaling_t": rep(self._scaling_t) - math.log(0.8 * split_N),
                "_rotation": rep(self._rotation),
                "_rotation_r": rep(self._rotation_r),
                "_opacity": rep(self._opacity),
                "_f_dc": rep(self._f_dc),
                "_f_rest": rep(self._f_rest),
                "_mu_d": rep(self._mu_d),
                "_scaling_d": rep(self._scaling_d),
                "_pd": rep(self._pd),
                "_td": rep(self._td),
            }
            self._append(new)

        prune = (self.get_opacity < opt.thresh_opa_prune).squeeze(-1)
        if opt.max_screen_size is not None:
            big_vs = self.max_radii2D > opt.max_screen_size
            big_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune = prune | big_vs | big_ws
        parents = torch.zeros(self.num_points, dtype=torch.bool, device=self.device)
        parents[:n0] = split_mask
        prune = prune | parents
        self._prune(prune)

        self.xyz_gradient_accum = torch.zeros((self.num_points, 1), device=self.device)
        self.t_gradient_accum = torch.zeros((self.num_points, 1), device=self.device)
        self.denom = torch.zeros((self.num_points, 1), device=self.device)
        return int(split_mask.sum()), int(clone_mask.sum()), int(prune.sum()), n_dyn

    def reset_opacity(self, value=0.01):
        new = inverse_sigmoid(torch.min(self.get_opacity, torch.full_like(self.get_opacity, value)))
        self._swap("_opacity", new, zero_state=True)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def stats(self):
        s_t = self.get_scaling_t
        s = torch.cat([self.get_scaling, self.get_scaling_t], dim=1)
        R4 = build_rotation_4d(self._rotation, self._rotation_r)
        L4 = R4 @ torch.diag_embed(s)
        S4 = L4 @ L4.transpose(-1, -2)
        vel = (S4[:, :3, 3] / S4[:, 3, 3].clamp(min=1e-12).unsqueeze(-1)).norm(dim=-1)
        return {
            "n": self.num_points,
            "std_t_med": s_t.median().item(),
            "std_t_max": s_t.max().item(),
            "vel_med": vel.median().item(),
            "vel_max": vel.max().item(),
            "scale_p_med": self.get_scaling.max(-1).values.median().item(),
            "opacity_med": self.get_opacity.median().item(),
        }

    def capture(self):
        return {
            "params": {n: getattr(self, n).detach().cpu() for n in self.PARAM_NAMES},
            "lambda_d": self._lambda_d.detach().cpu(),
            "agr": self.agr.state_dict() if self.agr is not None else None,
            "active_sh_degree": self.active_sh_degree,
            "active_sh_degree_t": self.active_sh_degree_t,
            "spatial_lr_scale": self.spatial_lr_scale,
        }

    def restore(self, state):
        for n, v in state["params"].items():
            setattr(self, n, nn.Parameter(v.to(self.device).requires_grad_(True)))
        self._lambda_d = state["lambda_d"].to(self.device)
        if state.get("agr") is not None and self.agr is not None:
            self.agr.load_state_dict(state["agr"])
        self.active_sh_degree = state["active_sh_degree"]
        self.active_sh_degree_t = state.get("active_sh_degree_t", 0)
        self.spatial_lr_scale = state.get("spatial_lr_scale", 1.0)
        n = self.num_points
        self.max_radii2D = torch.zeros(n, device=self.device)
        self.xyz_gradient_accum = torch.zeros((n, 1), device=self.device)
        self.t_gradient_accum = torch.zeros((n, 1), device=self.device)
        self.denom = torch.zeros((n, 1), device=self.device)

"""Standard 3DGS utilities (camera math, SH, losses, lr schedule)."""

import math

import numpy as np
import torch
import torch.nn.functional as F

C0 = 0.28209479177387814


# ---------------------------------------------------------------------------
# camera math (3DGS conventions)
# ---------------------------------------------------------------------------
def getWorld2View2(R, t, translate=np.array([0.0, 0.0, 0.0]), scale=1.0):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0
    C2W = np.linalg.inv(Rt)
    cam_center = (C2W[:3, 3] + translate) * scale
    C2W[:3, 3] = cam_center
    return np.float32(np.linalg.inv(C2W))


def getProjectionMatrix(znear, zfar, fovX, fovY):
    tanHalfFovY = math.tan(fovY / 2)
    tanHalfFovX = math.tan(fovX / 2)
    top, bottom = tanHalfFovY * znear, -tanHalfFovY * znear
    right, left = tanHalfFovX * znear, -tanHalfFovX * znear
    P = torch.zeros(4, 4)
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))


def focal2fov(focal, pixels):
    return 2 * math.atan(pixels / (2 * focal))


def get_nerfpp_norm(cam_centers: np.ndarray):
    """Nerf++-style scene centre/radius from training camera centres."""
    def closest_point_to_lines(origins, dirs):
        A = np.eye(3) - dirs[:, :, None] @ dirs[:, None, :]
        b = -np.einsum("nij,nj->ni", A, origins)
        return np.linalg.solve(A, b[..., None]).squeeze(-1).mean(0)

    center = closest_point_to_lines(
        cam_centers,
        (cam_centers - cam_centers.mean(0)) / np.linalg.norm(
            cam_centers - cam_centers.mean(0), axis=-1, keepdims=True
        ).clip(min=1e-9),
    )
    radius = np.linalg.norm(cam_centers - center, axis=-1).max() * 1.1
    return center, radius


# ---------------------------------------------------------------------------
# misc
# ---------------------------------------------------------------------------
def inverse_sigmoid(x):
    return torch.log(x / (1 - x))


def build_rotation(r: torch.Tensor) -> torch.Tensor:
    """Quaternion (w,x,y,z) -> rotation matrices (N,3,3)."""
    norm = torch.sqrt((r * r).sum(-1, keepdim=True) + 1e-12)
    q = r / norm
    R = torch.zeros((q.size(0), 3, 3), device=r.device, dtype=r.dtype)
    r0, r1, r2, r3 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R[:, 0, 0] = 1 - 2 * (r2 * r2 + r3 * r3)
    R[:, 0, 1] = 2 * (r1 * r2 - r0 * r3)
    R[:, 0, 2] = 2 * (r1 * r3 + r0 * r2)
    R[:, 1, 0] = 2 * (r1 * r2 + r0 * r3)
    R[:, 1, 1] = 1 - 2 * (r1 * r1 + r3 * r3)
    R[:, 1, 2] = 2 * (r2 * r3 - r0 * r1)
    R[:, 2, 0] = 2 * (r1 * r3 - r0 * r2)
    R[:, 2, 1] = 2 * (r2 * r3 + r0 * r1)
    R[:, 2, 2] = 1 - 2 * (r1 * r1 + r2 * r2)
    return R


def RGB2SH(rgb):
    return (rgb - 0.5) / C0


def strip_symmetric(cov):
    """(N,3,3) -> (N,6) in the 3DGS cov3D_precomp order."""
    return torch.stack(
        [cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]], dim=1
    )


def get_expon_lr_func(lr_init, lr_final, lr_delay_steps=0, lr_delay_mult=1.0, max_steps=1000000):
    def helper(step):
        if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
            return 0.0
        if lr_delay_steps > 0:
            delay_rate = lr_delay_mult + (1 - lr_delay_mult) * np.sin(
                0.5 * np.pi * np.clip(step / lr_delay_steps, 0, 1)
            )
        else:
            delay_rate = 1.0
        t = np.clip(step / max_steps, 0, 1)
        return delay_rate * np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t)

    return helper


def knn_mean_dist2(points: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Mean squared distance to the k nearest neighbours (3DGS init)."""
    try:
        from simple_knn._C import distCUDA2

        return distCUDA2(points)
    except Exception:
        pass
    n = points.shape[0]
    out = torch.empty((n,), device=points.device)
    for start in range(0, n, 2048):
        end = min(start + 2048, n)
        d = torch.cdist(points[start:end], points) ** 2
        rows = torch.arange(start, end, device=points.device).unsqueeze(1)
        cols = torch.arange(n, device=points.device).unsqueeze(0)
        d = d.masked_fill(rows == cols, float("inf"))
        out[start:end] = d.topk(min(k, n - 1), dim=-1, largest=False).values.mean(-1)
    return out


# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------
def l1_loss(pred, gt):
    return torch.abs(pred - gt).mean()


def _gaussian_window(window_size, sigma):
    g = torch.tensor([math.exp(-((x - window_size // 2) ** 2) / (2 * sigma**2)) for x in range(window_size)])
    return g / g.sum()


def ssim(img1, img2, window_size=11):
    channel = img1.size(-3)
    w = _gaussian_window(window_size, 1.5)
    window = (w.unsqueeze(1) @ w.unsqueeze(1).t()).float()[None, None].expand(channel, 1, window_size, window_size)
    window = window.to(device=img1.device, dtype=img1.dtype)
    if img1.dim() == 3:
        img1, img2 = img1[None], img2[None]

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    s2 = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    s12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu12
    C1, C2 = 0.01**2, 0.03**2
    m = ((2 * mu12 + C1) * (2 * s12 + C2)) / ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2))
    return m.mean()

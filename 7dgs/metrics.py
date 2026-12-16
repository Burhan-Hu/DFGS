"""PSNR / SSIM / LPIPS."""

import torch

from utils import ssim as _ssim


def psnr(pred, gt):
    mse = torch.mean((pred.clamp(0, 1) - gt.clamp(0, 1)) ** 2)
    return float("inf") if mse <= 0 else float(-10.0 * torch.log10(mse))


def ssim(pred, gt):
    return float(_ssim(pred.clamp(0, 1), gt.clamp(0, 1)))


def create_lpips(device="cuda"):
    try:
        import lpips

        m = lpips.LPIPS(net="alex").to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m
    except Exception as e:
        print(f"[metrics] LPIPS unavailable: {e}")
        return None


@torch.no_grad()
def lpips(model, pred, gt):
    if model is None:
        return float("nan")
    p = pred.clamp(0, 1) * 2 - 1
    g = gt.clamp(0, 1) * 2 - 1
    if p.dim() == 3:
        p, g = p[None], g[None]
    return float(model(p, g).mean())

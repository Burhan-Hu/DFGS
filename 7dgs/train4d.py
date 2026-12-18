#!/usr/bin/env python
"""Training on D-NeRF with the ported official 4DGS pipeline (+7DGS direction).

Official schedule (fudan-zvg/4d-gaussian-splatting, configs/dnerf):
  30k iterations, black background, reset opacity every 3000 (min->0.01),
  densify 500..15000 every 100, size prune after 3000, prune tau 0.005,
  SH degree +1 every 1000. 7DGS paper: batch size 4.
"""

import math
import os
import sys
import time
from random import randint

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import random_point_cloud, read_dnerf
from metrics import create_lpips, lpips, psnr, ssim
from model4d import Gaussian4D
from renderer4d import render
from utils import (get_nerfpp_norm, l1_loss, ssim as ssim_loss,
                   focal2fov, fov2focal, getWorld2View2, getProjectionMatrix)


class Opt:
    iterations = 30_000
    batch_size = 4
    lambda_dssim = 0.2
    position_lr_init = 0.00016
    position_lr_final = 0.0000016
    position_lr_delay_mult = 0.01
    position_lr_max_steps = 30_000
    feature_lr = 0.0025
    opacity_lr = 0.05
    scaling_lr = 0.005
    rotation_lr = 0.001
    means_d_lr = 2.5e-2  # 7DGS paper
    cov_diag_lr = 5e-2  # 7DGS paper
    percent_dense = 0.01
    thresh_opa_prune = 0.01  # paper sec. 5.1
    densification_interval = 100
    opacity_reset_interval = 3000
    densify_from_iter = 500
    densify_until_iter = 15_000
    densify_grad_threshold = 0.0002
    max_screen_size = 20.0
    sh_increase_interval = 1000
    agr_lr = 2e-4  # paper
    agr_start_iter = 3000  # paper
    # 7D split rule (paper sec. 4.4)
    dyn_split = True
    dyn_corr_thresh = 0.05  # times the scene extent
    dyn_temporal_thresh = 0.25  # normalised time
    lambda_bg = 0.0
    reset_value = 0.02
    eval_interval = 2000


def evaluate(pc, cameras, bg_color, lpips_model=None):
    ps, ss, ls = [], [], []
    for cam in cameras:
        img = render(cam, pc, bg_color)["render"].clamp(0, 1)
        gt = cam.original_image.clamp(0, 1)
        ps.append(psnr(img, gt))
        ss.append(ssim(img, gt))
        if lpips_model is not None:
            ls.append(lpips(lpips_model, img, gt))
    return float(np.mean(ps)), float(np.mean(ss)), (float(np.mean(ls)) if ls else float("nan"))


def so3_exp(w):
    """Rodrigues: axis-angle (3,) -> rotation matrix, gradient-safe."""
    th = w.norm().clamp_min(1e-9)
    k = w / th
    K = torch.zeros(3, 3, device=w.device)
    K[0, 1], K[0, 2], K[1, 2] = -k[2], k[1], -k[0]
    K = K - K.T
    th = th.clamp(max=math.pi)
    I = torch.eye(3, device=w.device)
    return I + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def apply_cam_delta(cam, dr, dt, dlogf):
    """Recompute a Camera in place from its base params + residual delta."""
    i = cam.param_idx
    R = so3_exp(dr[i]) @ cam.base_R
    T = cam.base_T + dt[i]
    dl = dlogf[i, 0].clamp(-0.2, 0.2)          # hard bound |Delta log f| <= log 1.22
    fx = cam.base_fx * torch.exp(dl)
    fy = cam.base_fy * torch.exp(dl)
    cam.FoVx = float(focal2fov(fx.detach().item(), cam.image_width))
    cam.FoVy = float(focal2fov(fy.detach().item(), cam.image_height))
    w2c = getWorld2View2(R.detach().cpu().numpy(), T.detach().cpu().numpy())
    dev = cam.base_R.device
    cam.world_view_transform = torch.tensor(
        w2c, dtype=torch.float32, device=dev).transpose(0, 1)
    cam.projection_matrix = getProjectionMatrix(
        cam.znear, cam.zfar, cam.FoVx, cam.FoVy).to(dev).transpose(0, 1)
    cam.full_proj_transform = cam.world_view_transform[None].bmm(
        cam.projection_matrix[None]).squeeze(0)
    cam.camera_center = cam.world_view_transform.inverse()[3, :3]
    cam.tanfovx = math.tan(cam.FoVx * 0.5)
    cam.tanfovy = math.tan(cam.FoVy * 0.5)
    cam.R, cam.T = R, T


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("-s", "--source_path", required=True)
    p.add_argument("-m", "--model_path", required=True)
    p.add_argument("--iterations", type=int, default=30_000)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--downscale", type=float, default=2.0)
    p.add_argument("--white_background", action="store_true")  # official D-NeRF: black
    p.add_argument("--lambda_d", type=float, default=0.05)
    p.add_argument("--no_direction", action="store_true")
    p.add_argument("--use_agr", action="store_true")
    p.add_argument("--no_dyn_split", action="store_true")
    p.add_argument("--tau", type=float, default=0.01)  # paper sec. 5.1: tau_min = 0.01
    p.add_argument("--reset_value", type=float, default=0.02)  # 2x margin above tau
    p.add_argument("--init_scale_t", type=float, default=None)
    p.add_argument("--lambda_t", type=float, default=1.0)
    p.add_argument("--init_points", type=int, default=100_000)
    p.add_argument("--eval_interval", type=int, default=2000)
    p.add_argument("--lambda_bg", type=float, default=0.0)
    # A: fixed intrinsics (default, what NeRF/3DGS-family pipelines assume)
    # B: oracle per-frame intrinsics read from each frame's fl_x / fl_y
    p.add_argument("--use_per_frame_intrinsics", action="store_true")
    p.add_argument("--init", default="",
                   help="warm-start weights (a gaussians_*.pth capture)")
    p.add_argument("--start_iter", type=int, default=0,
                   help="iteration offset for warm start (schedule anchor)")
    p.add_argument("--joint_cam", action="store_true",
                   help="joint per-frame camera refinement: trainable pose+focal "
                        "residuals (Delta-Pi) with trust region, around the "
                        "feedforward init carried by the scene jsons")
    p.add_argument("--cam_lr", type=float, default=1e-4)
    p.add_argument("--cam_trust", type=float, default=0.05,
                   help="nu: trust-region weight pulling residuals to zero")
    p.add_argument("--cam_smooth", type=float, default=0.2,
                   help="second-difference smoothness on the log-focal curve")
    p.add_argument("--cam_warmup", type=int, default=3000,
                   help="freeze residuals until this iteration")
    p.add_argument("--cam_freeze_last", type=int, default=2000,
                   help="re-freeze residuals for the final stretch")
    args = p.parse_args()

    opt = Opt()
    opt.iterations = args.iterations
    opt.batch_size = args.batch_size
    opt.eval_interval = args.eval_interval
    opt.lambda_bg = args.lambda_bg
    opt.dyn_split = not args.no_dyn_split
    opt.thresh_opa_prune = args.tau

    device = "cuda"
    torch.manual_seed(6666)
    np.random.seed(6666)
    os.makedirs(args.model_path, exist_ok=True)

    train_cams = read_dnerf(args.source_path, "train", args.white_background, args.downscale,
                            device, per_frame_intrinsics=args.use_per_frame_intrinsics)
    test_cams = read_dnerf(args.source_path, "test", args.white_background, args.downscale,
                           device, per_frame_intrinsics=args.use_per_frame_intrinsics)
    print(f"[4dgs] {len(train_cams)} train / {len(test_cams)} test views", flush=True)

    centers = np.stack([c.camera_center.cpu().numpy() for c in train_cams])
    center, radius = get_nerfpp_norm(centers)
    print(f"[4dgs] extent {radius:.3f}", flush=True)

    pc = Gaussian4D(lambda_d=args.lambda_d, lambda_t=args.lambda_t,
                    use_direction=not args.no_direction,
                    use_agr=args.use_agr, init_scale_t=args.init_scale_t, device=device)
    pts, colors = random_point_cloud(center, radius, args.init_points)
    pc.create_from_pcd(pts, colors, radius)
    if args.init:
        pc.restore(torch.load(args.init, map_location="cpu"))
        print(f"[4dgs] warm-started from {args.init} "
              f"(schedule anchor iter {args.start_iter})", flush=True)
    pc.training_setup(opt)

    bg_color = torch.tensor(
        [1.0, 1.0, 1.0] if args.white_background else [0.0, 0.0, 0.0], device=device
    )
    lpips_model = create_lpips(device)

    cam_dr = cam_dt = cam_dlogf = cam_opt = D2 = base_logf = None
    anchor_idx = 0
    if args.joint_cam:
        n_tr = len(train_cams)
        cam_dr = torch.zeros(n_tr, 3, device=device)
        cam_dt = torch.zeros(n_tr, 3, device=device)
        cam_dlogf = torch.zeros(n_tr, 1, device=device)
        for i, c in enumerate(train_cams):
            c.param_idx = i
            c.base_R = torch.as_tensor(
                np.asarray(c.R), dtype=torch.float32, device=device)
            c.base_T = torch.as_tensor(
                np.asarray(c.T), dtype=torch.float32, device=device)
            c.base_fx = fov2focal(c.FoVx, c.image_width)
            c.base_fy = fov2focal(c.FoVy, c.image_height)
        tss = [c.timestamp for c in train_cams]
        anchor_idx = int(np.argmin(tss))
        base_logf = torch.tensor(
            [math.log(max(fov2focal(c.FoVx, c.image_width), 1e-3))
             for c in train_cams], device=device)
        D2 = torch.zeros(max(n_tr - 2, 1), n_tr, device=device)
        for k in range(n_tr - 2):
            D2[k, k], D2[k, k + 1], D2[k, k + 2] = 1.0, -2.0, 1.0
        cam_opt = torch.optim.Adam([cam_dr, cam_dt, cam_dlogf], lr=args.cam_lr)
        print(f"[4dgs] joint camera refinement ON: {n_tr} frames, warmup "
              f"{args.cam_warmup}, freeze_last {args.cam_freeze_last}, "
              f"trust {args.cam_trust}, smooth {args.cam_smooth}, "
              f"anchor frame idx {anchor_idx}", flush=True)

    best_psnr = 0.0
    t0 = time.time()
    for iteration in range(args.start_iter + 1, opt.iterations + 1):
        pc.update_lr(iteration)
        if iteration % opt.sh_increase_interval == 0:
            pc.oneup_sh()
        if iteration == opt.agr_start_iter and pc.agr is not None:
            pc.set_agr_trainable(True)
            print(f"\n[4dgs] iter {iteration}: AGR trainable", flush=True)

        if cam_opt is not None:
            if iteration == args.cam_warmup + 1:
                for q in (cam_dr, cam_dt, cam_dlogf):
                    q.requires_grad_(True)
                print(f"[4dgs] iter {iteration}: camera residuals unfrozen",
                      flush=True)
            if iteration == opt.iterations - args.cam_freeze_last + 1:
                for q in (cam_dr, cam_dt, cam_dlogf):
                    q.requires_grad_(False)
                print(f"[4dgs] iter {iteration}: camera residuals re-frozen",
                      flush=True)
        views = [train_cams[randint(0, len(train_cams) - 1)] for _ in range(opt.batch_size)]
        cam_reg = None
        if cam_opt is not None and iteration > args.cam_warmup:
            # NOTE: apply_cam_delta runs per-view inside the render loop
            # (a batch can sample the same camera twice; one shared apply
            # subgraph would be backwarded twice)
            trust = ((cam_dr ** 2).sum() + (cam_dt ** 2).sum() / radius ** 2
                     + (cam_dlogf ** 2).sum())
            smooth = (D2 @ (base_logf + cam_dlogf[:, 0])).pow(2).mean()
            cam_reg = args.cam_trust * trust + args.cam_smooth * smooth
        loss_val = 0.0
        grads_batch, radii_batch, vis_batch = [], [], []
        for vi, cam in enumerate(views):
            if cam_reg is not None:
                apply_cam_delta(cam, cam_dr, cam_dt, cam_dlogf)
            pkg = render(cam, pc, bg_color)
            img = pkg["render"].clamp(0, 1)
            gt = cam.original_image.clamp(0, 1)
            loss = ((1 - opt.lambda_dssim) * l1_loss(img, gt) + opt.lambda_dssim * (1 - ssim_loss(img, gt))) / len(views)
            if cam.bg_mask is not None and opt.lambda_bg > 0:
                loss = loss + opt.lambda_bg * (img * cam.bg_mask[None]).mean() / len(views)
            if cam_reg is not None and vi == len(views) - 1:
                loss = loss + cam_reg
            loss.backward()  # per-view backward (official), screenspace grads retained
            loss_val += loss.item()
            grads_batch.append(pkg["viewspace_points"].grad[:, :2].norm(dim=-1).clone())
            radii_batch.append(pkg["radii"])
            vis_batch.append(pkg["visibility_filter"])

        with torch.no_grad():
            if iteration < opt.densify_until_iter:  # resets included (official)
                g = torch.stack(grads_batch, 1).sum(1)
                vis_count = torch.stack(vis_batch, 1).sum(1)
                vis_any = vis_count > 0
                g[vis_any] = g[vis_any] * opt.batch_size / vis_count[vis_any]
                pc.xyz_gradient_accum[vis_any, 0] += g[vis_any]
                pc.denom[vis_any] += 1
                r_max = torch.stack(radii_batch, 1).max(1).values
                pc.max_radii2D[vis_any] = torch.maximum(pc.max_radii2D[vis_any], r_max[vis_any])

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    opt.max_screen_size = 20.0 if iteration > opt.opacity_reset_interval else None
                    ns, nc, npr, ndyn = pc.densify_and_prune(opt, radius, r_max, vis_any)
                    if iteration % 1000 == 0:
                        print(f"\n[4dgs] iter {iteration}: split={ns} (7D-rule={ndyn}) clone={nc} prune={npr}", flush=True)

                # official: resets stop when densification stops.
                # reset value 0.02 keeps the 2x margin above tau_min=0.01
                # (3DGS uses 0.01/0.005)
                if iteration % opt.opacity_reset_interval == 0:
                    pc.reset_opacity(opt.reset_value)

            pc.optimizer.step()
            pc.optimizer.zero_grad(set_to_none=True)
        if cam_opt is not None and cam_dr.requires_grad:
            for q in (cam_dr, cam_dt, cam_dlogf):
                if q.grad is not None:
                    q.grad[anchor_idx].zero_()
            cam_opt.step()
            for q in (cam_dr, cam_dt, cam_dlogf):
                q.data[anchor_idx].zero_()
                q.grad = None

        if iteration % 100 == 0:
            print(f"\r[iter {iteration:6d}] loss={loss_val:.5f} pts={pc.num_points}", end="", flush=True)

        if iteration % opt.eval_interval == 0 or iteration == opt.iterations:
            p_, s_, l_ = evaluate(pc, test_cams, bg_color, lpips_model)
            st = pc.stats()
            if pc.agr is not None:
                with torch.no_grad():
                    d_p, d_t, d_d, d_s = pc.agr(pc._xyz, pc._t, torch.nn.functional.normalize(pc._mu_d, dim=-1), 0.5)
                print(f"    [AGR] |d_p|max={d_p.abs().max().item():.3f} |d_t|max={d_t.abs().max().item():.3f} "
                      f"|d_s|max={d_s.abs().max().item():.3f}", flush=True)
            print(
                f"\n[eval {iteration:6d}] PSNR={p_:.2f} SSIM={s_:.4f} LPIPS={l_:.4f} | "
                f"n={st['n']} sig_t(med/max)={st['std_t_med']:.3f}/{st['std_t_max']:.2f} "
                f"vel(med/max)={st['vel_med']:.2f}/{st['vel_max']:.1f} "
                f"scale_p={st['scale_p_med']:.4f} opa={st['opacity_med']:.3f}",
                flush=True,
            )
            torch.save(pc.capture(), os.path.join(args.model_path, "gaussians_latest.pth"))
            if cam_opt is not None:
                with torch.no_grad():
                    dmed = cam_dlogf.abs().median().item()
                    tmed = cam_dt.norm(dim=-1).median().item()
                    rmed = cam_dr.norm(dim=-1).median().rad2deg().item()
                print(f"    [cam] med|dlogf|={dmed:.4f} med|dt|={tmed:.4f} "
                      f"med|dr|={rmed:.3f}deg", flush=True)
                torch.save({"dr": cam_dr.cpu(), "dt": cam_dt.cpu(),
                            "dlogf": cam_dlogf.cpu(),
                            "names": [c.image_name for c in train_cams]},
                           os.path.join(args.model_path, "cam_delta.pth"))
            if p_ > best_psnr:
                best_psnr = p_
                torch.save(pc.capture(), os.path.join(args.model_path, "gaussians_best.pth"))

    torch.save(pc.capture(), os.path.join(args.model_path, "gaussians_final.pth"))
    print(f"\n[4dgs] done in {(time.time() - t0) / 60:.1f} min, best PSNR {best_psnr:.2f}", flush=True)


if __name__ == "__main__":
    main()

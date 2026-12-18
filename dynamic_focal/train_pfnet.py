#!/usr/bin/env python
"""PFNet pretraining: VGGT-based joint pose+focal feedforward predictor.

Implements PLAN_PF_JOINT_GS.md 方案一. VGGT-1B is the base (its camera head is
already a camera-token design: token 0 per frame + iterative refinement, and
already predicts per-frame FoV = intrinsics). We fine-tune it on InFlux++
Synth with GT supervision in a gauge-free formulation:

    L_rot:   geodesic of RELATIVE rotations  R_i R_j^T      (gauge-free)
    L_trans: relative camera translation in cam-i coords,
             direction cosine + log-magnitude (chunk-normalized, gauge-free)
    L_fov:   absolute FoV L1 + anchored log-ratio |log(f/f0)|  (intrinsic,
             gauge-free by construction -> the focal channel needs no alignment)
    L_u:     critic head predicts log1p(per-frame camera error) (detached)

Streaming scene pool: every invocation trains on whatever scenes are present
under synth/ (discover_scenes). To train on ALL InFlux++ scenes with limited
disk: train a round, --resume from train_state.pt, swap scene folders, repeat.
Keep VAL scenes (indoors_000000, nature_000001) and test scenes
(indoors_000070, indoors_000523) on disk at all times (VAL used for
monitoring; test never enters training -- RESERVED).

Resume: train_state.pt (trainable params as fp16 delta over the frozen
base + rng + step) is rewritten at every eval point; the optimizer restarts
fresh (constant-lr fine-tune, warm restart is negligible). Pass
--resume experiment_pfnet/train_state.pt to continue with a new scene batch.
Constant LR (fine-tune scale), so resume is exact.

Usage:
  python train_pfnet.py --steps 20000 --out experiment_pfnet
  python train_pfnet.py --steps 20000 --out experiment_pfnet \
      --resume experiment_pfnet/train_state.pt        # next scene batch
"""
import argparse
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_w import VAL, RESERVED, discover_scenes  # noqa: E402
from vggt.models.vggt import VGGT  # noqa: E402
from vggt.heads.camera_head import CameraHead  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

IN_H, IN_W = 196, 350          # 14 x 25 patches (x14); lowered from
                               # 294x518 for speed (7.5s/it -> target ~3s)
ORIG_W, ORIG_H = 1280, 720


class CameraHeadU(CameraHead):
    """CameraHead whose trunk_fn also returns the final per-frame feature."""

    def trunk_fn(self, pose_tokens, num_iterations):
        B, S, C = pose_tokens.shape
        pred = None
        lst = []
        feat = None
        for _ in range(num_iterations):
            if pred is None:
                module_input = self.embed_pose(
                    self.empty_pose_tokens.expand(B, S, -1))
            else:
                pred = pred.detach()
                module_input = self.embed_pose(pred)
            shift, scale, gate = self.poseLN_modulation(module_input).chunk(3, -1)
            modulated = gate * (self.adaln_norm(pose_tokens) * (1 + scale) + shift)
            modulated = modulated + pose_tokens
            modulated = self.trunk(modulated)
            feat = self.trunk_norm(modulated)
            delta = self.pose_branch(feat)
            pred = delta if pred is None else pred + delta
            from vggt.heads.camera_head import activate_pose
            activated = activate_pose(pred, trans_act=self.trans_act,
                                      quat_act=self.quat_act,
                                      fl_act=self.fl_act)
            lst.append(activated)
        return lst, feat


class PFNet(nn.Module):
    def __init__(self, base="facebook/VGGT-1B"):
        super().__init__()
        vggt = VGGT.from_pretrained(base)
        old = vggt.camera_head
        ch = CameraHeadU(dim_in=old.token_norm.normalized_shape[0])
        ch.load_state_dict(old.state_dict())
        self.aggregator = vggt.aggregator
        self.camera_head = ch
        self.u_head = nn.Sequential(nn.Linear(2048, 256), nn.GELU(),
                                    nn.Linear(256, 1))
        self._resnet_mean = vggt.aggregator._resnet_mean
        self._resnet_std = vggt.aggregator._resnet_std

    def forward(self, images):
        agg, _ = self.aggregator(images)
        enc_list, feat = self.camera_head(agg, 4)
        return enc_list[-1], self.u_head(feat).squeeze(-1)


class SceneBank:
    """On-the-fly window loader with a small LRU frame cache (uint8)."""

    def __init__(self, scene_dirs, seq_len, cache_scenes=3):
        self.seq_len = seq_len
        self.scenes = {}
        for sd in scene_dirs:
            meta = json.loads((sd / "transforms_train.json").read_text())
            n = len(meta["frames"])
            R_w2c, tw, fov = [], [], []
            for fr in meta["frames"]:
                c2w = np.array(fr["transform_matrix"], dtype=np.float64)
                c2w[:3, 1:3] *= -1.0
                R = c2w[:3, :3].T
                C = c2w[:3, 3]
                t = -R @ C
                sc = IN_W / ORIG_W
                fy = float(fr["fl_y"]) * sc
                fx = float(fr["fl_x"]) * sc
                fov.append((2 * math.atan((IN_H / 2) / fy),
                            2 * math.atan((IN_W / 2) / fx)))
                R_w2c.append(R)
                tw.append(t)
            self.scenes[sd.name] = dict(
                dir=sd, n=n, frames=[fr["file_path"] for fr in meta["frames"]],
                R=np.stack(R_w2c), t=np.stack(tw),
                fov=np.array(fov))
        self.cache = OrderedDict()
        self.cache_scenes = cache_scenes

    def _load(self, name):
        sc = self.scenes[name]
        arr = np.zeros((sc["n"], 3, IN_H, IN_W), dtype=np.uint8)
        from PIL import Image
        for i, fp in enumerate(sc["frames"]):
            p = sc["dir"] / fp
            if not p.exists():
                p = p.with_suffix(".png")
            im = Image.open(p).convert("RGB").resize(
                (IN_W, IN_H), Image.BILINEAR)
            arr[i] = np.asarray(im).transpose(2, 0, 1)
        return arr

    def window_at(self, name, s, seq_len):
        if name in self.cache:
            self.cache.move_to_end(name)
        else:
            self.cache[name] = self._load(name)
            while len(self.cache) > self.cache_scenes:
                self.cache.popitem(last=False)
        sc = self.scenes[name]
        sl = slice(s, min(s + seq_len, sc["n"]))
        imgs = torch.from_numpy(self.cache[name][sl]).float() / 255.0
        return (imgs, torch.from_numpy(sc["R"][sl]).float(),
                torch.from_numpy(sc["t"][sl]).float(),
                torch.from_numpy(sc["fov"][sl]).float())

    def window(self, name, rng):
        sc = self.scenes[name]
        s = int(rng.integers(0, sc["n"] - self.seq_len + 1))
        return self.window_at(name, s, self.seq_len)


def rot_losses(Ra, Rb):
    """Chordal (gradient-safe) + geodesic deg (no-grad, eps-clamped)."""
    chordal = ((Ra - Rb) ** 2).sum((-2, -1))
    with torch.no_grad():
        tr = torch.einsum("nii->n", Ra @ Rb.transpose(-1, -2))
        c = torch.clip((tr - 1) / 2, -1 + 1e-6, 1 - 1e-6)
        deg = torch.acos(c).rad2deg()
    return chordal, deg


def geodesic_deg(Ra, Rb):
    return rot_losses(Ra, Rb)[1]


def cam_losses(Rp, tp, Rg, tg, fovp, fovg):
    """Rp/tp/Rg/tg: (S,3,3)/(S,3); fov: (S,2). All gauge-free."""
    Cp = -torch.einsum("nij,nj->ni", Rp.transpose(-1, -2), tp)
    Cg = -torch.einsum("nij,nj->ni", Rg.transpose(-1, -2), tg)
    S = Rp.shape[0]
    i, j = torch.triu_indices(S, S, offset=1, device=Rp.device)
    Rrel_p = Rp[i] @ Rp[j].transpose(-1, -2)
    Rrel_g = Rg[i] @ Rg[j].transpose(-1, -2)
    rot_err, rot_deg = rot_losses(Rrel_p, Rrel_g)
    vp = torch.einsum("nij,nj->ni", Rp[i], Cp[j] - Cp[i])
    vg = torch.einsum("nij,nj->ni", Rg[i], Cg[j] - Cg[i])
    cos = torch.cosine_similarity(vp, vg, dim=-1, eps=1e-4).clamp(-1, 1)
    # zoom-only segments have ~zero GT baseline: direction is noise there,
    # down-weight pairs by baseline magnitude (w in [0,1])
    ng = vg.norm(dim=-1)
    w = (ng / ng.median().clamp_min(1e-6)).clamp(0.0, 1.0)
    dir_loss = (1 - cos) * w
    mag_loss = (vp.norm(dim=-1) / ng.clamp_min(1e-6)).clamp_min(1e-4).log().abs() * w
    # per-frame focal error (absolute + anchored at frame 0)
    fov_err = (fovp - fovg).abs().mean(-1)
    anchor = (fovp - fovp[0:1] - (fovg - fovg[0:1])).abs().mean(-1)
    fov_pair = 0.5 * (fov_err[i] + fov_err[j])
    rot_pf = torch.zeros(S, device=Rp.device)
    tr_pf = torch.zeros(S, device=Rp.device)
    rot_pf.index_add_(0, i, rot_err)
    rot_pf.index_add_(0, j, rot_err)
    tr_pf.index_add_(0, i, dir_loss + mag_loss)
    tr_pf.index_add_(0, j, dir_loss + mag_loss)
    per_frame_err = rot_pf / (S - 1) + tr_pf / (S - 1) + fov_err
    return dict(rot=rot_err.mean(), rot_deg=rot_deg.mean(),
                trans=(dir_loss + mag_loss).sum() / w.sum().clamp_min(1e-6),
                fov=fov_err.mean(), anchor=anchor.mean(),
                per_frame=per_frame_err.detach())


@torch.no_grad()
def evaluate(model, bank, val_names, device, seq_len):
    from scipy.stats import rankdata
    model.eval()
    rot, trans, fov_abs, fov_anc, ue, ua = [], [], [], [], [], []
    for name in val_names:
        if name not in bank.scenes:
            continue
        n = bank.scenes[name]["n"]
        for s in range(0, max(n - seq_len, 1), max(n // 4, 1)):
            imgs, Rg, tg, fovg = bank.window_at(name, s, seq_len)
            enc, u = model(imgs[None].to(device))
            ext, _ = pose_encoding_to_extri_intri(
                enc, image_size_hw=(IN_H, IN_W))
            Rp = ext[0, :, :3, :3]
            tp = ext[0, :, :3, 3]
            fovp = enc[0, :, 7:]
            ls = cam_losses(Rp, tp, Rg.to(device), tg.to(device),
                            fovp, fovg.to(device))
            rot.append(float(ls["rot_deg"]))
            trans.append(float(ls["trans"]))
            fov_abs.append(float(ls["fov"]))
            fov_anc.append(float(ls["anchor"]))
            ue.append(u[0].cpu().numpy())
            ua.append(ls["per_frame"].cpu().numpy())
    if not rot:
        return None
    ue, ua = np.concatenate(ue), np.concatenate(ua)
    ru, ra = rankdata(ue), rankdata(ua)
    denom = np.sqrt(((ru - ru.mean()) ** 2).sum() * ((ra - ra.mean()) ** 2).sum())
    return dict(rot_deg=float(np.mean(rot)),
                trans=float(np.mean(trans)),
                fov_abs=float(np.mean(fov_abs)),
                fov_anchor=float(np.mean(fov_anc)),
                u_spearman=float(((ru - ru.mean()) * (ra - ra.mean())).sum()
                                 / max(denom, 1e-9)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seq_len", type=int, default=6)
    ap.add_argument("--freeze_blocks", type=int, default=12)
    ap.add_argument("--w_rot", type=float, default=1.0)
    ap.add_argument("--w_trans", type=float, default=1.0)
    ap.add_argument("--w_fov", type=float, default=5.0)
    ap.add_argument("--w_anchor", type=float, default=2.0)
    ap.add_argument("--w_u", type=float, default=0.3)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--out", default="experiment_pfnet")
    ap.add_argument("--resume", default="")
    ap.add_argument("--base", default="facebook/VGGT-1B")
    ap.add_argument("--train_exclude", nargs="+",
                    default=["indoors_000000", "nature_000001"],
                    help="scenes kept on disk for VAL monitoring but excluded "
                         "from the training pool (set to a nonexistent name "
                         "to train on everything including them)")
    args = ap.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = "cuda"
    scenes = discover_scenes()
    pool = [sd.name for sd in scenes if sd.name not in set(args.train_exclude)]
    val_names = [n for n in ("indoors_000000", "nature_000001")
                 if any(sd.name == n for sd in scenes)]
    print(f"pool: {len(pool)} scenes | VAL present: {val_names}", flush=True)
    missing = [n for n in ("indoors_000000", "nature_000001")
               if n not in pool]
    if missing:
        print(f"WARNING: VAL scenes missing from disk: {missing} "
              f"(do not delete them when swapping scene batches)", flush=True)

    model = PFNet(args.base).to(device)
    model.train()          # enables gradient checkpointing in the aggregator
    n_all = sum(p.numel() for p in model.parameters())
    frozen = 0
    for name, p in model.named_parameters():
        if name.startswith("aggregator.patch_embed.") or \
                any(name.startswith(f"aggregator.blocks.{k}.")
                    for k in range(args.freeze_blocks)):
            p.requires_grad_(False)
            frozen += p.numel()
    print(f"params {n_all/1e6:.0f}M, frozen {frozen/1e6:.0f}M "
          f"(patch_embed + blocks[:{args.freeze_blocks}])", flush=True)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01)

    start = 0
    if args.resume:
        st = torch.load(args.resume, map_location=device)
        own = dict(model.named_parameters())
        for k, v in st["delta"].items():
            own[k].data.copy_(v.float().to(device))
        rng = np.random.default_rng()
        rng.bit_generator.state = st["rng_np"]
        torch.random.set_rng_state(st["torch"].cpu())
        start = st["step"]
        print(f"resumed from {args.resume} at step {start} "
              f"({len(st['delta'])} trainable tensors; optimizer restarted)",
              flush=True)

    bank = SceneBank(scenes, args.seq_len)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    t0 = time.time()
    for step in range(start + 1, args.steps + 1):
        name = pool[int(rng.integers(len(pool)))]
        imgs, Rg, tg, fovg = bank.window(name, rng)
        imgs = imgs[None].to(device)
        enc, u = model(imgs)
        ext, _ = pose_encoding_to_extri_intri(enc, image_size_hw=(IN_H, IN_W))
        Rp = ext[0, :, :3, :3]
        tp = ext[0, :, :3, 3]
        fovp = enc[0, :, 7:]
        ls = cam_losses(Rp, tp, Rg.to(device), tg.to(device),
                        fovp, fovg.to(device))
        u_tgt = torch.log1p(ls["per_frame"])
        loss = (args.w_rot * ls["rot"] + args.w_trans * ls["trans"] +
                args.w_fov * ls["fov"] + args.w_anchor * ls["anchor"])
        l_u = ((u - u_tgt).abs().mean())
        loss = loss + args.w_u * l_u
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 5.0)
        opt.step()
        if step % 50 == 0 or step <= 10:
            print(f"step {step}: loss={loss.item():.4f} "
                  f"rot={ls['rot_deg'].item():.3f}deg "
                  f"trans={ls['trans'].item():.4f} "
                  f"fov={ls['fov'].item():.5f}rad "
                  f"({(time.time()-t0)/step:.2f}s/it)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, bank, val_names, device, args.seq_len)
            if ev:
                print(f"  VAL: rot={ev['rot_deg']:.3f}deg "
                      f"trans={ev['trans']:.4f} fov={ev['fov_abs']:.5f}rad "
                      f"anchor={ev['fov_anchor']:.5f} "
                      f"U_spearman={ev['u_spearman']:.3f}", flush=True)
            model.train()
            # disk-friendly save: trainable params in fp16 only ("delta" over
            # the frozen base); optimizer is rebuilt on resume (fresh AdamW,
            # constant-lr fine-tune -> warm restart is negligible).
            delta = {k: v.detach().half().cpu() for k, v in
                     model.named_parameters() if v.requires_grad}
            torch.save({"delta": delta, "step": step,
                        "rng_np": rng.bit_generator.state,
                        "torch": torch.random.get_rng_state()},
                       out / "train_state.pt")
            print(f"  [ckpt] step {step} saved "
                  f"({sum(v.numel() for v in delta.values())/1e6:.0f}M params, "
                  f"fp16 delta)", flush=True)


if __name__ == "__main__":
    main()

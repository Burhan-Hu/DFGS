#!/usr/bin/env python
"""Entry-wise gradient check for ba_solver (development tool)."""
import sys, math
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_focal_trend import load_scene
from scipy.spatial.transform import Rotation
import experiment_s_ba as S

scene = load_scene(Path('synth/indoors/indoors_000070'), with_gt=True)
n = 40
gap1 = [g for g in S.load_gap_pairs('experiment_r_vggt/match_cache_indoors_000070.npz', gap=1) if g[0] < n-1]
tracks = sorted([t for t in S.build_tracks(gap1, n, min_len=3) if t[-1][0] < n], key=len, reverse=True)[:6000]
gt = scene.gt_focal[:n]
zp = np.load('experiment_r_vggt/vggt_poses_070.npz'); Rv, Cv = zp['R_w2c'][:n], zp['C'][:n]
fv = np.load('experiment_r_vggt/vggt_focal_070.npz')['focal_px'][:n].astype(np.float64)
pp = (scene.size[0]/2.0, scene.size[1]/2.0)
B, knots = S.hat_basis(scene.times[:n], 8)
kk = [np.flatnonzero(B[fr]>0) for fr in range(n)]
kni = np.array([k if len(k)==2 else np.pad(k,(0,2-len(k))) for k in kk])
keep = np.ones(len(tracks), bool); Xl = []
for k, t in enumerate(tracks):
    (fa, xa) = t[0]; (fb, xb) = t[-1]
    Xk, ok = S.triangulate_dlt(Rv[fa], Cv[fa], fv[fa], Rv[fb], Cv[fb], fv[fb], pp, xa[None,:], xb[None,:])
    Xl.append(Xk[0]); zs=[]; good=True
    for fr, xy in t:
        d = Xk[0] - Cv[fr]
        zc = float((Rv[fr] @ d)[2]); zs.append(zc)
        pr = fv[fr] * (Rv[fr] @ d)[:2] / (zc if abs(zc)>1e-9 else 1e-9) + np.asarray(pp)
        if np.linalg.norm(pr - xy) > 10.0: good=False; break
    if not good or min(zs) < 0.05 or max(zs) > 1e4: keep[k] = False
tracks = [t for k,t in enumerate(tracks) if keep[k]]
X = np.stack(Xl)[keep]
obs_f = np.array([fr for t in tracks for fr,xy in t])
obs_t = np.array([k for k,t in enumerate(tracks) for _ in t])
obs_xy = np.array([xy for t in tracks for fr,xy in t])
f_init = fv.copy(); f_init[0] = gt[0]
FS = 1.5
def wc(R, C, theta, X):
    f_all = np.exp(B@theta)
    d = X[obs_t] - C[obs_f]
    Xc = np.einsum('oij,oj->oi', R[obs_f], d)
    z = Xc[:,2]; zf = 0.01*max(float(np.median(np.abs(z))),1e-6)
    zs = np.where(np.abs(z)<zf, np.sign(z+1e-12)*zf, z)
    proj = f_all[obs_f][:,None]*(Xc[:,:2]/zs[:,None]) + pp
    r = proj - obs_xy
    rn = np.linalg.norm(r,axis=1)
    return float((FS*FS*(np.sqrt(1+(rn/FS)**2)-1)).sum())
theta0 = np.empty(8); theta0[0]=math.log(gt[0])
theta0[1:] = np.linalg.lstsq(B[:,1:], np.log(f_init)-B[:,0]*math.log(gt[0]), rcond=None)[0]
import ba_solver
cap = {}
orig = ba_solver.np.linalg.solve
def spy(A,b):
    cap['g']=b.copy(); return orig(A,b)
ba_solver.np.linalg.solve = spy
ba_solver.solve_lm(Rv, Cv, np.log(f_init), X, B, kni, obs_f, obs_t, obs_xy, pp, float(gt[0]), f_scale=FS, iters=1, verbose=False, lam_smooth=0.0)
ba_solver.np.linalg.solve = orig
g = cap['g']
nP6=(n-1)*6
rv0 = Rotation.from_matrix(Rv[1:]).as_rotvec()
def set_state(pvec):
    rv = pvec[:nP6].reshape(n-1,6); dth = np.concatenate([[0.], pvec[nP6:]])
    R2=Rv.copy(); C2=Cv.copy()
    R2[1:] = Rotation.from_rotvec(rv[:,:3] + rv0).as_matrix()
    C2[1:] = Cv[1:] + rv[:,3:]
    return wc(R2, C2, theta0+dth, X)
p0v = np.zeros(len(g))
okc=0; tot=0
for i in list(range(0, nP6, 53)) + list(range(nP6, len(g))):
    h = 1e-5
    e = np.zeros(len(g)); e[i] = h
    gn = (set_state(p0v+e) - set_state(p0v-e))/(2*h)
    ga = -g[i]
    r = gn/ga if abs(ga)>1e-6 else float('nan')
    tot += 1
    if abs(ga) > 1e-6:
        if abs(r-1) < 0.15: okc += 1
        else: print(f"  BAD idx={i} ga={ga:.5g} gn={gn:.5g} ratio={r:.3f}")
print(f"gradient check (isotropic weight): {okc}/{tot} within 15%")

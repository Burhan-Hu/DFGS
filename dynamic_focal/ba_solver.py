#!/usr/bin/env python
"""Custom sparse LM solver for the spline-focal BA (Schur complement).

scipy trf stalled on this problem (trust region collapsed after one iteration
despite a verified-correct FD Jacobian), so this implements the standard BA
solver directly, structured like COLMAP:

  per iteration:
    1. analytic Jacobians + soft-L1 IRLS weights
    2. eliminate 3D points (per-track 3x3 normal blocks, batched inverse)
    3. dense LM solve on the reduced camera+spline system
       ((n-1)*6 + K-1 unknowns, ~1300 for 220 frames - trivial Cholesky)
    4. back-substitute point updates
    5. accept/reject with Levenberg damping adaptation

Conventions: poses are world->cam rotation R and camera center C;
X_cam = R (X - C); projection x = f * X_cam[:2] / X_cam[2] + pp.
Free variables: poses of frames 1..n-1 (rotvec 3 + C 3), knots 1..K-1.
Gauges: frame-0 pose fixed; knot 0 pinned to log f_anchor; world scale held
by a soft penalty on C_1.x (focal is scale-invariant, so no focal bias).
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation


def scatter_add(A, idx, vals):
    """A[idx[i]] += vals[i] for arbitrary trailing dims (np.add.at-safe)."""
    ntr = int(np.prod(vals.shape[1:]))
    flat_idx = idx.reshape(-1, 1) * ntr + np.arange(ntr)[None, :]
    np.add.at(A.reshape(-1), flat_idx.ravel(),
              vals.reshape(len(idx), -1).ravel())



def solve_lm(R_init, C_init, logf_init, X_init, B, kni, obs_f, obs_t, obs_xy,
             pp, f_anchor, lam_smooth=0.3, f_scale=1.5, iters=80,
             gauge_weight=100.0, lam_pose=0.0, freeze_poses=False,
             lam_focal=0.0, init_state=None, verbose=True,
             ratio_obs=None):
    """ratio_obs: optional (idx_a, idx_b, value, weight) arrays of pairwise
    log-focal-ratio observations (e.g. W+TTT predictions). Added as an exact
    linear term w*((B_b-B_a).theta - val)^2 on the spline block."""
    n = B.shape[0]
    K = B.shape[1]
    M = X_init.shape[0]
    O = len(obs_f)
    nP6 = (n - 1) * 6
    free = obs_f >= 1
    fo = (obs_f[free] - 1)

    if init_state is not None:
        R = init_state["R"].copy()
        C = init_state["C"].copy()
        theta = init_state["theta"].copy()
        X = init_state["X"].copy()
    else:
        R = R_init.copy()
        C = C_init.copy()
        # free knot fit to the VGGT init; the frame-0 anchor is enforced as a
        # SOFT constraint below (a hard pin on knot 0 distorts the first hat
        # interval: measured 0.28 log deviation, init cost 319k vs 49k).
        theta = np.linalg.lstsq(B, logf_init, rcond=None)[0]
        X = X_init.copy()
    c1x0 = C_init[1, 0].copy() if n > 1 else 0.0

    lam = 1.0
    stall = 0
    xi_prior = np.concatenate([Rotation.from_matrix(R_init[1:]).as_rotvec(),
                               C_init[1:]], axis=1).ravel()
    theta_prior = np.linalg.lstsq(B, logf_init, rcond=None)[0]
    prev_cost = None
    history = []

    D = np.diff(np.eye(K), axis=0)                     # (K-1, K) first diff

    def robust_cost():
        f_all = np.exp(B @ theta)
        d = X[obs_t] - C[obs_f]
        Xc = np.einsum('oij,oj->oi', R[obs_f], d)
        z = Xc[:, 2]
        zfloor = 0.05 * max(float(np.median(np.abs(z))), 1e-6)
        zs = np.where(np.abs(z) < zfloor, np.sign(z + 1e-12) * zfloor, z)
        proj = f_all[obs_f][:, None] * (Xc[:, :2] / zs[:, None]) + pp
        r = proj - obs_xy
        rn = np.linalg.norm(r, axis=1)
        zr = rn / f_scale
        return float((f_scale ** 2 * (np.sqrt(1 + zr * zr) - 1)).sum())

    for it in range(iters):
        if it == 0:
            print(f"    [dbg0] init robust cost={robust_cost():.1f} "
                  f"max|logf-fit - logf_init|={np.abs(B @ theta - logf_init).max():.4f} "
                  f"theta[0]-loganchor={theta[0]-math.log(f_anchor):.4f}", flush=True)
        f_all = np.exp(B @ theta)
        d = X[obs_t] - C[obs_f]
        Xc = np.einsum('oij,oj->oi', R[obs_f], d)
        z = Xc[:, 2]
        zfloor = 0.05 * max(float(np.median(np.abs(z))), 1e-6)
        zs = np.where(np.abs(z) < zfloor, np.sign(z + 1e-12) * zfloor, z)
        proj = f_all[obs_f][:, None] * (Xc[:, :2] / zs[:, None]) + pp
        r = proj - obs_xy
        # correct isotropic soft-l1 IRLS weight: cost rho(||r||/f) gives
        # per-observation scalar weight w^2 = rho'(z)/z = (1+z^2)^-1/2 with
        # z = ||r||/f, applied to BOTH components of the observation.
        rn = np.linalg.norm(r, axis=1, keepdims=True)
        w = (1.0 + (rn / f_scale) ** 2) ** (-0.25)               # (O,1)
        wr = w * r
        Bv = B[obs_f]                                            # (O,K)
        pmp_w = (proj - pp) * w                                  # (O,2)

        finv = f_all[obs_f] / zs
        Rof = R[obs_f]
        xn = Xc[:, :2] / zs[:, None]
        Jx = finv[:, None, None] * np.stack([
            Rof[:, 0, :] - xn[:, 0:1] * Rof[:, 2, :],
            Rof[:, 1, :] - xn[:, 1:2] * Rof[:, 2, :]], axis=1)   # (O,2,3)
        Xx = np.zeros((O, 3, 3))
        Xx[:, 0, 1] = -Xc[:, 2]
        Xx[:, 0, 2] = Xc[:, 1]
        Xx[:, 1, 0] = Xc[:, 2]
        Xx[:, 1, 2] = -Xc[:, 0]
        Xx[:, 2, 0] = -Xc[:, 1]
        Xx[:, 2, 1] = Xc[:, 0]
        Jc = np.concatenate([-np.einsum('oai,obj->oaj', Jx, Xx), -Jx],
                            axis=2)                               # (O,2,6)
        Jx_w = Jx * w[:, :, None]
        Jc_w = Jc * w[:, :, None]

        # ---- point blocks -------------------------------------------------
        A = np.zeros((M, 3, 3))
        scatter_add(A, obs_t, np.einsum('oia,oib->oab', Jx_w, Jx_w))
        b = np.zeros((M, 3))
        scatter_add(b, obs_t, -np.einsum('oia,oi->oa', Jx_w, wr))
        # damping relative to each point's own scale: near-singular tracks
        # (weak geometry) get small updates instead of 1e9 amplification
        trA = np.trace(A, axis1=1, axis2=2)
        # absolute floor relative to the median track scale: short/collinear
        # tracks have near-singular A and would otherwise let the point update
        # (and Schur terms) explode by ~1e9
        med_trA = max(float(np.median(trA)), 1e-12)
        reg = np.maximum(1e-6 * trA / 3.0, 1e-3 * med_trA / 3.0) + 1e-12
        Ainv = np.linalg.inv(A + reg[:, None, None] * np.eye(3))
        import os as _os
        if _os.environ.get('BA_NO_SCHUR'):
            Ainv = Ainv * 0.0

        # ---- direct camera/spline blocks ----------------------------------
        Jc_f = Jc_w[free]
        wr_f = wr[free]
        Bv_f = Bv[free]
        pmp_f = pmp_w[free]
        F = n - 1
        Hcc = np.zeros((F, 6, 6))
        scatter_add(Hcc, fo, np.einsum('oai,obi->oab', Jc_f, Jc_f))
        gcc = np.zeros((F, 6))
        scatter_add(gcc, fo, -np.einsum('oia,oi->oa', Jc_f, wr_f))

        Jcp = np.einsum('oia,oi->oa', Jc_f, pmp_f)               # (Of,6)
        Hct = np.zeros((F, 6, K))
        scatter_add(Hct, fo, Jcp[:, :, None] * Bv_f[:, None, :])
        Htt = (pmp_w[:, 0:1] * Bv).T @ (pmp_w[:, 0:1] * Bv) + \
              (pmp_w[:, 1:2] * Bv).T @ (pmp_w[:, 1:2] * Bv)
        gtt = -(pmp_w[:, 0:1] * Bv).T @ wr[:, 0] - \
              (pmp_w[:, 1:2] * Bv).T @ wr[:, 1]
        if it == 0:
            print(f"    [dbg] |gcc_direct|={np.linalg.norm(gcc):.3g} "
                  f"|gtt_direct|={np.linalg.norm(gtt):.3g} "
                  f"|pmp_w|={np.linalg.norm(pmp_w):.3g} "
                  f"|wr|={np.linalg.norm(wr):.3g} "
                  f"|Bv|max={np.abs(Bv).max():.3g} "
                  f"|Ainv|max={np.abs(Ainv).max():.3g} "
                  f"|b|max={np.abs(b).max():.3g}", flush=True)

        # ---- Schur complement ---------------------------------------------
        E1 = np.einsum('oia,oib->oab', Jc_w, Jx_w)               # (O,6,3)
        u = np.einsum('oia,oi->oa', Jx_w, pmp_w)                 # (O,3)
        E2 = u[:, :, None] * Bv[:, None, :]                      # (O,3,K)
        Ainv_t = Ainv[obs_t]
        b_t = b[obs_t]
        # Hcc -= E1^T Ainv E1 (per frame)
        Hcc_s = np.einsum('oab,obc,odc->oad', E1[free], Ainv_t[free], E1[free])
        scatter_add(Hcc, fo, -Hcc_s)
        # gcc += E1^T Ainv b
        # reduced rhs: -Jc^T W R + E1 Ainv (Jx^T W R) = gcc_direct - E1 Ainv b
        corr = -np.einsum('oab,ob->oa', E1[free],
                          np.einsum('oab,ob->oa', Ainv_t[free], b_t[free]))
        scatter_add(gcc, fo, corr)
        # Hct -= E1^T Ainv E2
        Hct_s = np.einsum('oab,obc,ocd->oad', E1[free], Ainv_t[free],
                          E2[free])
        scatter_add(Hct, fo, -Hct_s)
        # Htt -= E2^T Ainv E2
        Htt -= np.einsum('oab,obd->oad', E2.transpose(0, 2, 1), np.einsum('obc,ocd->obd', Ainv_t, E2)).sum(0)
        # gtt += E2^T Ainv b
        _schur = np.einsum('oab,ob->a',
                         np.einsum('oab,obc->oac', E2.transpose(0, 2, 1), Ainv_t),
                         b_t)
        if it == 0:
            print(f"    [dbg] |gtt_schur|={np.linalg.norm(_schur):.3g} "
                  f"|E2|max={np.abs(E2).max():.3g} "
                  f"|u|max={np.abs(u).max():.3g}", flush=True)
        gtt -= _schur

        # ---- assemble reduced system --------------------------------------
        idx_t = np.arange(K)
        if freeze_poses:
            nP6e = 0
        else:
            nP6e = nP6
        H_full = np.zeros((nP6 + K, nP6 + K))
        Hb = np.zeros((F, 6, F, 6))
        Hb[np.arange(F), :, np.arange(F), :] = Hcc
        H_full[:nP6, :nP6] = Hb.reshape(nP6, nP6)
        H_full[:nP6, nP6:] = Hct[:, :, idx_t].reshape(nP6, K)
        H_full[nP6:, :nP6] = H_full[:nP6, nP6:].T
        H_full[nP6:, nP6:] = Htt[np.ix_(idx_t, idx_t)]
        assert H_full.shape[0] == nP6 + K
        g_full = np.concatenate([gcc.ravel(), gtt[idx_t]])

        # smoothness penalty on theta differences
        H_full[nP6:, nP6:] += lam_smooth * (D.T @ D)
        g_full[nP6:] += -lam_smooth * (D.T @ (D @ theta))
        # weak prior of the focal spline toward the init curve (VGGT or the
        # stage-A solution): stops free poses from dragging theta into a
        # compensation basin during joint refinement
        if lam_focal > 0.0:
            H_full[nP6:, nP6:] += lam_focal * np.eye(K)
            g_full[nP6:] += -lam_focal * (theta - theta_prior)
        # frame-0 focal anchor (soft gauge): w_a * (B[0] theta - log anchor)
        B0 = B[0]
        a_res = float(B0 @ theta) - math.log(f_anchor)
        H_full[nP6:, nP6:] += gauge_weight * np.outer(B0, B0)
        g_full[nP6:] += -gauge_weight * B0 * a_res
        # scale gauge: soft pin C_1.x
        H_full[3, 3] += gauge_weight
        g_full[3] += -gauge_weight * (C[1, 0] - c1x0)
        # pose prior: weak pull toward the VGGT init (countermeasure against
        # the focal-depth null-space - without it, poses+points absorb focal
        # error and theta barely moves). lam_pose ~ 1e12 freezes poses
        # (diagnostic oracle for the information ceiling).
        if lam_pose > 0.0:
            xi_cur = np.concatenate(
                [Rotation.from_matrix(R[1:]).as_rotvec(), C[1:]],
                axis=1).ravel()
            H_full[:nP6, :nP6] += lam_pose * np.eye(nP6)
            g_full[:nP6] += -lam_pose * (xi_cur - xi_prior)

        # pairwise ratio observations on the spline (exact linear term)
        if ratio_obs is not None:
            ia, ib, val, wgt = ratio_obs
            for ra, rb, rv, rw in zip(ia, ib, val, wgt):
                dvec = B[rb] - B[ra]
                rr = float(dvec @ theta) - rv
                H_full[nP6:, nP6:] += rw * np.outer(dvec, dvec)
                g_full[nP6:] += -rw * dvec * rr

        # ---- LM solve -------------------------------------------------------
        # damping diagonal: floor at a fraction of the mean POSITIVE diagonal.
        # Flooring negatives at 1e-6 instead leaves undamped holes (Schur-
        # corrected blocks can be indefinite); g then floods through those
        # directions and the trust-box clamps a bad-direction giant step.
        diag = np.diag(H_full).copy()
        pos = diag[diag > 0]
        dmean = float(pos.mean()) if len(pos) else 1.0
        diag = np.maximum(diag, 1e-6 * dmean)
        Hd = H_full + lam * np.diag(diag) + 1e-9 * dmean * np.eye(len(H_full))
        try:
            delta = np.linalg.solve(Hd, g_full)
        except np.linalg.LinAlgError:
            lam *= 10
            continue
        # trust-box clamps: the focal/point direction of the reduced system is
        # nearly singular (focal-depth ambiguity), so LM steps in weak
        # directions explode nonlinearly. Clamp per-block steps.
        delta = delta.copy()
        rv_d = delta[:nP6].reshape(-1, 6)
        rv_d[:, :3] = np.clip(rv_d[:, :3], -0.005, 0.005)     # rotvec
        rv_d[:, 3:] = np.clip(rv_d[:, 3:], -0.01, 0.01)     # translation
        delta[nP6:] = np.clip(delta[nP6:], -0.003, 0.003)     # log-focal knots

        # ---- apply trial step ----------------------------------------------
        rv = delta[:nP6].reshape(F, 6)
        dth = delta[nP6:]
        R_new = R.copy()
        C_new = C.copy()
        # additive update in the same rotvec parameterization the Jacobian
        # was derived for: X_cam = exp(omega)(X - C). Using from_rotvec(delta)
        # alone would REPLACE the pose with ~identity (the trial-step
        # explosion that rejected every iteration).
        cur_rv = Rotation.from_matrix(R[1:]).as_rotvec()
        R_new[1:] = Rotation.from_rotvec(cur_rv + rv[:, :3]).as_matrix()
        C_new[1:] = C[1:] + rv[:, 3:]
        theta_new = theta + dth
        X_new = X.copy()
        dc_obs = rv[fo]                                          # (Of,6)
        v = np.einsum('oac,oc->oa', Jc_f, dc_obs) + \
            (Bv_f @ dth)[:, None] * pmp_f
        db = np.zeros((M, 3))
        scatter_add(db, obs_t[free], -np.einsum('oia,oi->oa', Jx_w[free], v))
        dX = 0.3 * np.einsum('oab,ob->oa', Ainv, b + db)
        dn = np.linalg.norm(dX, axis=1, keepdims=True)
        scale = np.minimum(1.0, 1.0 / np.maximum(dn, 1e-12))
        X_new = X + dX * scale

        # ---- accept / reject -------------------------------------------------
        cost_now = robust_cost()
        if it == 0:
            _dX = 0.3 * np.einsum('oab,ob->oa', Ainv, b)
            _Xs = X + _dX * np.minimum(1.0, 1.0 / np.maximum(np.linalg.norm(_dX, axis=1, keepdims=True), 1e-12))
            _Xbak = X.copy()
            X = _Xs
            print(f"    [dbg0] pure-point-update cost={robust_cost():.1f} "
                  f"|dX|max={np.linalg.norm(_dX,axis=1).max():.4f}", flush=True)
            X = _Xbak
        if prev_cost is None:
            prev_cost = cost_now
        R_t, C_t, X_t, th_t = R, C, X, theta
        R, C, X, theta = R_new, C_new, X_new, theta_new
        cost_new = robust_cost()
        history.append(cost_new)
        if verbose and (it % 10 == 0 or it == iters - 1):
            print(f"  LM it {it}: cost={cost_new:.1f} lam={lam:.1e} "
                  f"accepted={cost_new <= cost_now}", flush=True)
        if cost_new <= cost_now:
            lam = max(lam / 10, 1e-9)
            stall = 0 if cost_now - cost_new > 1e-6 * max(1, cost_now) \
                else stall + 1
            prev_cost = cost_new
        else:
            R, C, X, theta = R_t, C_t, X_t, th_t
            lam = min(lam * 10, 1e9)
            stall += 1
            prev_cost = cost_now
        if stall >= 25:
            if verbose:
                print(f"  LM converged (stall) at it {it}", flush=True)
            break

    return dict(R=R, C=C, theta=theta, X=X, cost=prev_cost,
                history=history)

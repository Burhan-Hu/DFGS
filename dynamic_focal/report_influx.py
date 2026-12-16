#!/usr/bin/env python
"""Consolidate per-frame PSNR/SSIM/LPIPS + implied-focal sweeps into one report."""

import csv
import pathlib

import numpy as np

BASE = pathlib.Path(__file__).resolve().parent
PERF = BASE / "perframe"
SWEEP = BASE / "sweep"

CASES = [
    ("indoors/indoors_000070", "indoors_000070", "20k", "20k",
     "indoors_000070_A.csv", "indoors_000070_B.csv"),
    ("indoors_full/indoors_000523", "indoors_000523", "20k", "20k",
     "indoors_000523_A.csv", "indoors_000523_B.csv"),
    ("nature/nature_000283", "nature_000283", "14k", "10k",
     "nature_000283_A_latest.pth", "nature_000283_B_best.pth"),
]


def rows(p):
    return list(csv.DictReader(open(p)))


def f(rs, k):
    return np.array([float(r[k]) for r in rs])


def main():
    print("=" * 108)
    print("表 1  重建质量 (test split, 20 帧/场景)")
    print("=" * 108)
    print(f"{'scene':<18}{'iter A/B':>9}{'pts A':>9}{'pts B':>9} | "
          f"{'PSNR A':>7}{'PSNR B':>7}{'Δ':>7} | {'SSIM A':>7}{'SSIM B':>7} | "
          f"{'LPIPS A':>8}{'LPIPS B':>8}")
    print("-" * 108)
    for scene, bench, ita, itb, fa, fb in CASES:
        A, B = rows(PERF / fa), rows(PERF / fb)
        print(f"{bench:<18}{ita + '/' + itb:>9}{int(A[0]['n_points']):>9,}"
              f"{int(B[0]['n_points']):>9,} | "
              f"{f(A,'psnr').mean():>7.2f}{f(B,'psnr').mean():>7.2f}"
              f"{f(B,'psnr').mean()-f(A,'psnr').mean():>+7.2f} | "
              f"{f(A,'ssim').mean():>7.4f}{f(B,'ssim').mean():>7.4f} | "
              f"{f(A,'lpips').mean():>8.4f}{f(B,'lpips').mean():>8.4f}")

    print()
    print("=" * 108)
    print("表 2  InFlux++ 式内参指标 — 模型隐含焦距 (逐帧焦距扫描 argmax PSNR)")
    print("=" * 108)
    print(f"{'scene':<18}{'var':<5}{'GT fx range':>16}{'implied fx range':>19}"
          f"{'err med':>9}{'err mean':>10}{'R@1%':>7}{'R@10%':>7}{'R@20%':>7}")
    print("-" * 108)
    for scene, bench, _, _, _, _ in CASES:
        for var in ("A", "B"):
            p = SWEEP / f"{bench}_{var}.csv"
            if not p.exists():
                print(f"{bench:<18}{var:<5}  (missing)")
                continue
            R = rows(p)
            gt, im = f(R, "fx_gt"), f(R, "fx_implied")
            err = f(R, "err_pct")
            print(f"{bench:<18}{var:<5}{gt.min():>7.0f}-{gt.max():<8.0f}"
                  f"{im.min():>8.0f}-{im.max():<10.0f}"
                  f"{np.median(err):>8.1f}%{err.mean():>9.1f}%"
                  f"{100*(err<=1).mean():>6.0f}%{100*(err<=10).mean():>6.0f}%"
                  f"{100*(err<=20).mean():>6.0f}%")
    print("-" * 108)
    print("cx / cy: InFlux++ Synth 全部 1841 个场景均为 (W/2, H/2)，误差恒 0，该两项无区分度。")
    print("EPE: 需要真正的内参预测器 + 每帧点云，本项目未提供，故不报告。")


if __name__ == "__main__":
    main()

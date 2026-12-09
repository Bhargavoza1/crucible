"""How the real OpenArm follows its targets (p15r): from Kartik Rana's LeRobot recordings
(NIATphysicalAI/openarm_marker_drawer_3cam, 30 fps): per joint, the action is the leader's
position (the follower's target) and observation.state the follower's measured position.
Measured here, so the sim's robot noise is set from data and not guessed:

  1. lag:    the follower moves toward its target: s[t+1] - s[t] = alpha (a[t - d] - s[t]) + c,
             d the dead time (frames, fractional: a between two frames), alpha the share of
             the gap closed per frame (the PD's speed). Best d and alpha per joint (least
             squares on the frames where the target moves), and how well that fits (R^2).
  2. offset: target - measured while the arm is still (target and position not moving): a
             steady offset is the PD holding against gravity (or friction) without a
             feed-forward; its spread over poses says whether it follows the pose (gravity).
  3. noise:  the measured position's frame-to-frame jitter while still (second difference).
  4. grip:   the gripper's measured opening while its target is closed (holding a marker).

  conda activate crucible-tools
  pip install huggingface_hub pandas pyarrow    # if missing
  python tools/real_motion_check.py                       # downloads data/ and meta/ only (no videos)
  python tools/real_motion_check.py --root ~/path/to/the/dataset   # a local copy

Prints a table; --json writes the numbers.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

NAMES = [f"right_j{k}" for k in range(1, 8)] + ["right_grip"] + [f"left_j{k}" for k in range(1, 8)] + ["left_grip"]


def load(root):
    files = sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))
    if not files:
        raise SystemExit(f"no parquet files under {root}/data")
    df = pd.concat([pd.read_parquet(f, columns=["action", "observation.state", "episode_index", "frame_index"])
                    for f in files], ignore_index=True)
    df = df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    A = np.stack(df["action"].to_numpy()).astype(np.float64)
    S = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
    return A, S, df["episode_index"].to_numpy()


def episodes(ep):
    cuts = np.flatnonzero(np.diff(ep)) + 1
    return np.split(np.arange(len(ep)), cuts)


def shifted(a, d):
    """a delayed by d frames (fractional: between frames), for t >= ceil(d) + 1 (else nan)"""
    k = int(np.floor(d))
    f = d - k
    out = np.full_like(a, np.nan)
    if k + 1 < len(a):
        out[k + 1:] = (1 - f) * a[1:len(a) - k] + f * a[:len(a) - k - 1]
    return out


def fit_lag(A, S, eps, j, delays):
    best = None
    for d in delays:
        X, Y = [], []
        for idx in eps:
            a, s = A[idx, j], S[idx, j]
            ad = shifted(a, d)
            moving = np.abs(np.gradient(a)) > 1e-3  # the target moves (rad / frame)
            ok = moving[:-1] & ~np.isnan(ad[:-1])
            X.append((ad[:-1] - s[:-1])[ok])
            Y.append((s[1:] - s[:-1])[ok])
        x, y = np.concatenate(X), np.concatenate(Y)
        if len(x) < 100:
            return None
        # with a constant (the steady offset: s settles a little short of the target)
        M = np.stack([x, np.ones_like(x)], 1)
        (alpha, c), *_ = np.linalg.lstsq(M, y, rcond=None)
        alpha = float(alpha)
        r2 = 1 - float(np.sum((y - alpha * x - c) ** 2) / np.sum((y - y.mean()) ** 2))
        if best is None or r2 > best[2]:
            best = (d, alpha, r2, len(x))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="NIATphysicalAI/openarm_marker_drawer_3cam")
    ap.add_argument("--root", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    if not root:
        from huggingface_hub import snapshot_download
        root = snapshot_download(a.repo, repo_type="dataset", allow_patterns=["data/*", "data/**", "meta/*"])
    A, S, ep = load(root)
    eps = [e for e in episodes(ep) if len(e) > 20]
    print(f"{len(eps)} episodes, {len(A)} frames; |values| up to {np.abs(S).max():.2f} (rad expected, < 6.3)")
    vel_a = np.concatenate([np.abs(np.gradient(A[e], axis=0)) for e in eps])
    vel_s = np.concatenate([np.abs(np.gradient(S[e], axis=0)) for e in eps])
    Acat = np.concatenate([A[e] for e in eps])
    Scat = np.concatenate([S[e] for e in eps])
    delays = np.round(np.arange(0.0, 6.01, 0.1), 2)
    out = {}
    print(f"{'joint':11s} {'dead time':>14s} {'alpha':>6s} {'R2':>5s} | {'still: target - measured (mrad)':>34s} | "
          f"{'jitter':>7s}")
    print(f"{'':11s} {'frames (ms)':>14s} {'':6s} {'':5s} | {'median':>8s} {'p10':>8s} {'p90':>8s} {'frames':>7s} | "
          f"{'mrad':>7s}")
    for j, name in enumerate(NAMES):
        lag = fit_lag(A, S, eps, j, delays)
        still = (vel_a[:, j] < 2e-4) & (vel_s[:, j] < 2e-4)
        off = (Acat[still, j] - Scat[still, j]) * 1000
        jit = []
        for e in eps:
            s = S[e, j]
            v = np.abs(np.gradient(s))
            dd = s[2:] - 2 * s[1:-1] + s[:-2]
            m = (v[1:-1] < 2e-4)
            jit.append(dd[m])
        jit = np.concatenate(jit)
        jitter = float(np.std(jit) / np.sqrt(6)) * 1000 if len(jit) > 10 else float("nan")  # white noise: var(dd) = 6 var
        row = {"name": name}
        if lag:
            row.update(dead_frames=lag[0], dead_ms=lag[0] * 1000 / 30, alpha=lag[1], r2=lag[2], fit_frames=lag[3])
        if len(off):
            row.update(off_median=float(np.median(off)), off_p10=float(np.percentile(off, 10)),
                       off_p90=float(np.percentile(off, 90)), still_frames=int(len(off)))
        row["jitter_mrad"] = jitter
        out[name] = row
        lag_txt = f"{lag[0]:4.1f} ({lag[0] * 1000 / 30:5.0f})" if lag else "      -       "
        al = f"{lag[1]:6.3f} {lag[2]:5.2f}" if lag else "     -     -"
        of = (f"{row['off_median']:8.1f} {row['off_p10']:8.1f} {row['off_p90']:8.1f} {row['still_frames']:7d}"
              if len(off) else f"{'-':>8s} {'-':>8s} {'-':>8s} {0:7d}")
        print(f"{name:11s} {lag_txt:>14s} {al} | {of} | {jitter:7.2f}")
    # the grippers: measured while the target says closed (|target| small) and the measured
    # opening stays (holding something)
    for j, name in ((7, "right_grip"), (15, "left_grip")):
        closed = np.abs(Acat[:, j]) < 0.05
        held = closed & (np.abs(Scat[:, j]) > 0.05)
        print(f"{name}: target closed in {closed.sum()} frames; of them measured open > 0.05 rad (holding) "
              f"{held.sum()}: measured |opening| median {np.median(np.abs(Scat[held, j])) if held.any() else float('nan'):.3f} "
              f"rad, p10 {np.percentile(np.abs(Scat[held, j]), 10) if held.any() else float('nan'):.3f}, "
              f"p90 {np.percentile(np.abs(Scat[held, j]), 90) if held.any() else float('nan'):.3f}")
        out[name]["held_median"] = float(np.median(np.abs(Scat[held, j]))) if held.any() else None
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()

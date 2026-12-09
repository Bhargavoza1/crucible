"""How the real OpenArm follows its targets (p15r): from Kartik Rana's LeRobot recordings
(NIATphysicalAI/openarm_marker_drawer_3cam, 30 fps): per joint, the action is the leader's
position (the follower's target) and observation.state the follower's measured position.
Measured here, so the sim's robot noise is set from data and not guessed:

  1. lag:    how many frames (fractional) the measured position's velocity follows the
             target's (the peak of their correlation), and the tracking error while the
             target moves.
  2. offset: target - measured while the arm is still (target and position not moving): a
             steady offset is the PD holding against gravity (or friction) without a
             feed-forward; its spread over poses says whether it follows the pose (gravity).
  3. noise:  the measured position's frame-to-frame jitter while still (second difference).
  4. grip:   the gripper's measured opening while its target is closed (holding a marker).

  conda activate crucible-tools
  pip install huggingface_hub pandas pyarrow    # if missing
  python tools/real_motion_check.py                       # downloads data/ and meta/ only (no videos)
  python tools/real_motion_check.py --root ~/path/to/the/dataset   # a local copy

The sim on the same targets (p15r, apps/replay_app):
  python tools/real_motion_check.py --export_csv runs/real_targets.csv
  CRUCIBLE_ROBOT_NOISE=off ./build/apps/replay_app --in runs/real_targets.csv --out runs/sim_replay.csv
  python tools/real_motion_check.py --csv runs/sim_replay.csv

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


def load_csv(path):
    """replay_app's output (or --export_csv's): episode, frame, a0..a15, s0..s15"""
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return d[:, 2:18], d[:, 18:34], d[:, 0].astype(int)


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


def fit_lag(A, S, eps, j):
    """the lag L (frames, fractional; > 0: the measured position follows the target L frames
    later): the peak of the correlation between the target's and the measured position's
    velocities over shifts -6 .. 8, refined by a parabola through the peak and its
    neighbours; and the correlation there"""
    shifts = np.arange(-6, 9)
    corr = []
    for L in shifts:
        X, Y = [], []
        for idx in eps:
            va, vs = np.diff(A[idx, j]), np.diff(S[idx, j])
            if L >= 0:
                x, y = va[:len(va) - L], vs[L:]
            else:
                x, y = va[-L:], vs[:len(vs) + L]
            X.append(x), Y.append(y)
        x, y = np.concatenate(X), np.concatenate(Y)
        corr.append(float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else 0.0)
    corr = np.array(corr)
    k = int(np.argmax(corr))
    lag = float(shifts[k])
    if 0 < k < len(corr) - 1:
        c0, c1, c2 = corr[k - 1], corr[k], corr[k + 1]
        den = c0 - 2 * c1 + c2
        if den < 0:
            lag += 0.5 * (c0 - c2) / den
    return lag, float(corr[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="NIATphysicalAI/openarm_marker_drawer_3cam")
    ap.add_argument("--root", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--csv", default="", help="measure a CSV (replay_app's output) instead of the recordings")
    ap.add_argument("--export_csv", default="", help="write the recordings' targets and states as CSV (for replay_app)")
    a = ap.parse_args()
    if a.csv:
        A, S, ep = load_csv(a.csv)
    else:
        root = os.path.expanduser(a.root)
        if not root:
            from huggingface_hub import snapshot_download
            root = snapshot_download(a.repo, repo_type="dataset", allow_patterns=["data/*", "data/**", "meta/*"])
        A, S, ep = load(root)
    if a.export_csv:
        os.makedirs(os.path.dirname(os.path.abspath(a.export_csv)), exist_ok=True)
        frame = np.concatenate([np.arange(len(e)) for e in episodes(ep)])
        head = "episode,frame," + ",".join(f"a{k}" for k in range(16)) + "," + ",".join(f"s{k}" for k in range(16))
        np.savetxt(a.export_csv, np.column_stack([ep, frame, A, S]), delimiter=",", header=head, comments="",
                   fmt=["%d", "%d"] + ["%.6f"] * 32)
        print(f"wrote {a.export_csv}: {len(A)} frames")
        return
    eps = [e for e in episodes(ep) if len(e) > 20]
    print(f"{len(eps)} episodes, {len(A)} frames; |values| up to {np.abs(S).max():.2f} (rad expected, < 6.3)")
    vel_a = np.concatenate([np.abs(np.gradient(A[e], axis=0)) for e in eps])
    vel_s = np.concatenate([np.abs(np.gradient(S[e], axis=0)) for e in eps])
    Acat = np.concatenate([A[e] for e in eps])
    Scat = np.concatenate([S[e] for e in eps])
    out = {}
    print(f"{'joint':11s} {'lag':>14s} {'corr':>5s} {'moving':>7s} | {'still: target - measured (mrad)':>34s} | "
          f"{'jitter':>7s}")
    print(f"{'':11s} {'frames (ms)':>14s} {'':5s} {'err mrad':>7s} | {'median':>8s} {'p10':>8s} {'p90':>8s} {'frames':>7s} | "
          f"{'mrad':>7s}")
    for j, name in enumerate(NAMES):
        lag = fit_lag(A, S, eps, j)
        moving = vel_a[:, j] > 2e-3  # the target moving (rad / frame: 3.4 deg/s and more)
        err_moving = float(np.median(np.abs(Acat[moving, j] - Scat[moving, j]))) * 1000 if moving.any() else float("nan")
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
        row.update(lag_frames=lag[0], lag_ms=lag[0] * 1000 / 30, lag_corr=lag[1], err_moving_mrad=err_moving)
        if len(off):
            row.update(off_median=float(np.median(off)), off_p10=float(np.percentile(off, 10)),
                       off_p90=float(np.percentile(off, 90)), still_frames=int(len(off)))
        row["jitter_mrad"] = jitter
        out[name] = row
        lag_txt = f"{lag[0]:4.2f} ({lag[0] * 1000 / 30:5.0f})"
        al = f"{lag[1]:5.2f} {err_moving:7.1f}"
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
    for j, name in ((7, "right_grip"), (15, "left_grip")):
        q = [0, 1, 5, 50, 95, 99, 100]
        print(f"{name}: target percentiles {q}: {np.round(np.percentile(Acat[:, j], q), 3).tolist()}")
        print(f"{' ' * len(name)}  measured percentiles      : {np.round(np.percentile(Scat[:, j], q), 3).tolist()}")
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()

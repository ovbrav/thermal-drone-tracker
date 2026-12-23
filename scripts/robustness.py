"""Tracker robustness to worse detections (k2), from cached detections only, frozen settings.

    python scripts/robustness.py   -> results/paper-checks/robustness_damaged_detections.json

Fixed in docs/prereg_cpu_k2_k4.md (2026-12-22) before running. Data and scoring as cpu_analyses.py:
Anti-UAV410 test (official rules) and CST Anti-UAV test (its own rules), cache a410_s10_ft, settings
configs/tracker_tuned.json, unchanged. Each damage is applied to the cached detections of every frame
after frame 1 (frame 1 is the given box), independently per frame:
  drop p      each detection removed with probability p (p = 0.05, 0.10, 0.20, 0.40)
  jitter j    centre moved by N(0, j*w) and N(0, j*h), width and height each scaled by exp(N(0, j))
              (j = 0.05, 0.10, 0.20); the appearance patch is left as cached
  false r     Poisson(r) extra boxes per frame (r = 0.1, 0.5), centred uniformly in the frame; size,
              score and patch copied together from a random cached detection of the same sequence whose
              score is at or below that sequence's median detection score (the clutter-like half)
10 seeds per damage (0-9); random stream seeded by (seed, damage index, sequence index).
Reported per set and damage: mSA averaged over seeds, min and max over seeds, 95% bootstrap interval over
sequences (per-sequence SA averaged over seeds, 10,000 draws), and the paired difference against the
undamaged run with its interval. Robustness only: the frozen settings do not change whatever it shows.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace  # noqa: F401
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import cpu_analyses as ca  # noqa: E402
from tdt.detect import load_cache  # noqa: E402
from tdt.metrics import state_accuracy  # noqa: E402
from tdt.tracker import track_cached  # noqa: E402

DAMAGES = [("none", 0.0)] + [("drop", p) for p in (0.05, 0.10, 0.20, 0.40)] + \
          [("jitter", j) for j in (0.05, 0.10, 0.20)] + [("false", r) for r in (0.1, 0.5)]
SEEDS = range(10)
OUT = Path(os.environ.get("ROBUST_OUT", REPO / "results/paper-checks/robustness_damaged_detections.json"))
_SIZE = {}


def frame_size(seq):
    if seq.name not in _SIZE:
        from PIL import Image
        with Image.open(seq.frames[0]) as im:
            _SIZE[seq.name] = im.size
    return _SIZE[seq.name]


def damage(c, kind, v, rng, W, H):
    if kind == "none":
        return c
    n = c["n_frames"]
    off, B, S = c["offsets"], c["boxes"].astype(np.float64), c["scores"]
    P = c.get("patches")
    if kind == "false":
        med = np.median(S) if len(S) else 0.0
        pool = np.flatnonzero(S <= med)
    nb, ns, npt, noff = [], [], [], [0]
    for i in range(n):
        a, b = off[i], off[i + 1]
        bi, si = B[a:b].copy(), S[a:b].copy()
        pi = P[a:b].copy() if P is not None else None
        if i >= 1:
            if kind == "drop":
                keep = rng.random(len(bi)) >= v
                bi, si = bi[keep], si[keep]
                pi = pi[keep] if pi is not None else None
            elif kind == "jitter" and len(bi):
                w, h = bi[:, 2] - bi[:, 0], bi[:, 3] - bi[:, 1]
                cx = (bi[:, 0] + bi[:, 2]) / 2 + rng.normal(0, v, len(bi)) * w
                cy = (bi[:, 1] + bi[:, 3]) / 2 + rng.normal(0, v, len(bi)) * h
                w = w * np.exp(rng.normal(0, v, len(bi))); h = h * np.exp(rng.normal(0, v, len(bi)))
                bi = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
            elif kind == "false" and len(pool):
                k = rng.poisson(v)
                if k:
                    src = rng.choice(pool, k)
                    w, h = B[src, 2] - B[src, 0], B[src, 3] - B[src, 1]
                    cx, cy = rng.uniform(0, W, k), rng.uniform(0, H, k)
                    bi = np.concatenate([bi, np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)])
                    si = np.concatenate([si, S[src]])
                    if pi is not None:
                        pi = np.concatenate([pi, P[src]])
        nb.append(bi); ns.append(si)
        if pi is not None:
            npt.append(pi)
        noff.append(noff[-1] + len(bi))
    d = dict(c)
    d["boxes"] = np.concatenate(nb).astype(np.float32) if nb else B[:0].astype(np.float32)
    d["scores"] = np.concatenate(ns).astype(np.float32)
    d["offsets"] = np.array(noff)
    if P is not None:
        d["patches"] = np.concatenate(npt) if npt else P[:0]
    return d


def _one(args):
    k, di, seed = args
    s = ca._G["seqs"][k]
    kind, v = DAMAGES[di]
    W, H = frame_size(s)
    c = damage(load_cache(ca._G["cache"] / f"{s.name}.npz"), kind, v, np.random.default_rng([seed, di, k]), W, H)
    boxes, _ = track_cached(s.init_box, c, ca.CFG)
    return k, di, seed, state_accuracy(boxes, s, ca._G["variant"])


def boot_mean(x, B=10_000, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(x), (B, len(x)))
    return [round(float(q), 2) for q in np.quantile(100 * x[idx].mean(1), (0.025, 0.975))]


def main():
    w = int(os.environ.get("CPU_WORKERS", 6))
    if OUT.exists() and "--force" not in sys.argv:
        print("exists, skipped:", OUT); return
    res = {"doc": __doc__.replace("\n", " "), "seeds": len(SEEDS), "rows": {}}
    for name in ca.SETS:
        ca._init(name)
        n = len(ca._G["seqs"])
        sa = np.full((len(DAMAGES), len(SEEDS), n), np.nan)
        jobs = [(k, 0, 0) for k in range(n)] + [(k, di, s) for di in range(1, len(DAMAGES)) for s in SEEDS for k in range(n)]
        with ProcessPoolExecutor(w, initializer=ca._init, initargs=(name,)) as ex:
            for k, di, s, v in ex.map(_one, jobs, chunksize=8):
                sa[di, s, k] = v
        sa[0, :, :] = sa[0, 0, :]
        base = sa[0, 0]
        rows = {}
        for di, (kind, v) in enumerate(DAMAGES):
            per = sa[di].mean(0)
            by_seed = 100 * sa[di].mean(1)
            rows[f"{kind} {v}" if kind != "none" else "undamaged"] = {
                "mSA": round(100 * float(per.mean()), 2), "ci95_over_sequences": boot_mean(per),
                "seed_min": round(float(by_seed.min()), 2), "seed_max": round(float(by_seed.max()), 2),
                "vs_undamaged": ca.paired(per, base)}
            print(name, kind, v, rows[list(rows)[-1]]["mSA"], flush=True)
        res["rows"][name] = {"sequences": n, "damages": rows}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

"""Tune the tracker's thresholds on the VAL split only, by random search over cached detections.

    python -m tdt.tune --root ~/datasets/AntiUAV410 --cache a410_s10 --trials 300 --out configs/tracker_tuned.json

The test split is never read here. The winning settings are frozen into a JSON file (with the trial
count, seed and val score written next to them) before the test split is tracked once.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from tdt.data import load_split
from tdt.detect import ROOT, load_cache
from tdt.metrics import state_accuracy
from tdt.tracker import TrackerConfig, track_cached

SPACE = {  # name: (low, high, kind). Widened 2026-12-14: an oracle-detector trial run put coast and radius at the old upper edges.
    "accept": (0.05, 0.6, "float"),
    "present": (0.05, 0.6, "float"),
    "presence_decay": (0.0, 0.97, "float"),
    "coast": (0, 40, "int"),
    "reacquire_after": (2, 80, "int"),
    "radius": (1.5, 20.0, "float"),
    "radius_growth": (0.0, 1.0, "float"),
    "w_motion": (0.1, 1.0, "float"),
    "w_app": (0.0, 1.0, "float"),
    "w_size": (0.0, 0.5, "float"),
    "score_power": (0.5, 2.0, "float"),
    "velocity_gain": (0.0, 1.0, "float"),
}
_DATA: list = []


def sample(rng: np.random.Generator) -> dict:
    out = {}
    for k, (lo, hi, kind) in SPACE.items():
        out[k] = int(rng.integers(lo, hi + 1)) if kind == "int" else round(float(rng.uniform(lo, hi)), 3)
    return out


def _init(data):
    global _DATA
    _DATA = data


def score(params: dict, variant: str = "antiuav410") -> float:
    cfg = replace(TrackerConfig(), **params)
    return float(np.mean([state_accuracy(track_cached(seq.init_box, c, cfg)[0], seq, variant) for seq, c in _DATA]))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", default="val", choices=("val",), help="val only, on purpose")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cache-root", type=Path, default=ROOT / "cache")
    ap.add_argument("--out", type=Path, default=Path("configs/tracker_tuned.json"))
    a = ap.parse_args(argv)
    seqs = load_split(a.root / a.split)
    if a.limit:
        seqs = seqs[: a.limit]
    cdir = a.cache_root / a.cache / a.root.name / a.split
    data = [(s, load_cache(cdir / f"{s.name}.npz")) for s in seqs]
    rng = np.random.default_rng(a.seed)
    trials = [TrackerConfig().as_dict() | {}] + [sample(rng) for _ in range(a.trials - 1)]
    trials = [{k: t[k] for k in SPACE} for t in trials]
    t0 = time.time()
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(data,)) as ex:
            scores = list(ex.map(score, trials, chunksize=4))
    else:
        _init(data)
        scores = [score(t) for t in trials]
    order = np.argsort(scores)[::-1]
    best = trials[int(order[0])]
    log = {"tracker": best, "val_mSA": scores[int(order[0])], "default_val_mSA": scores[0],
           "trials": a.trials, "seed": a.seed, "split": a.split, "cache": a.cache, "sequences": len(seqs),
           "minutes": round((time.time() - t0) / 60, 1), "top5": [[scores[int(i)], trials[int(i)]] for i in order[:5]]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(log, indent=1) + "\n")
    print(f"best val mSA {100 * log['val_mSA']:.2f} (default {100 * scores[0]:.2f}) -> {a.out}")


if __name__ == "__main__":
    main()

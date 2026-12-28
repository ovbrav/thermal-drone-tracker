"""Tracker analyses of the frozen system, from cached detections only (no detector, no retuning).

    python scripts/cpu_analyses.py ablation      -> results/paper-checks/ablation.json
    python scripts/cpu_analyses.py sensitivity   -> results/paper-checks/settings_sensitivity.json
    python scripts/cpu_analyses.py breakdown     -> results/paper-checks/breakdown_vs_siamdt.json

Data: Anti-UAV410 test (official toolkit rules) and CST Anti-UAV test (zero-shot, its own rules), cache
a410_s10_ft, settings configs/tracker_tuned.json. Scores per sequence with tdt.metrics, the code that matches
the official toolkits. Intervals: paired bootstrap over sequences, 10,000 draws.
ablation: each part of the tracker switched off one at a time, everything else frozen.
sensitivity: each tuned setting moved by -50/-25/-10/+10/+25/+50 %, one at a time. Sensitivity only: the
  frozen settings do not change whatever this shows.
breakdown: our per-sequence SA against SiamDT's (results/baselines/siamdt_test.json, A410 test) by toolkit
  attribute and by target size (median visible box side, pixels).
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tdt.data import load_split  # noqa: E402
from tdt.detect import ROOT, load_cache  # noqa: E402
from tdt.metrics import state_accuracy  # noqa: E402
from tdt.run import load_config, variant_for  # noqa: E402
from tdt.tracker import track_cached  # noqa: E402

D = Path.home() / "datasets/thermal-drone-tracker"
SETS = {
    "AntiUAV410_test": (D / "raw/AntiUAV410/test", D / "_toolkits/Anti-UAV410/annos/test/att"),
    "CST_test": (D / "raw/CST-AntiUAV/test", D / "_toolkits/CST-Anti-UAV/annos/test/att"),
}
CFG = load_config(REPO / "configs/tracker_tuned.json")
OFF = {
    "no camera-motion compensation": {"camera_motion": False},
    "no appearance term (w_app 0)": {"w_app": 0.0},
    "no motion term (w_motion 0)": {"w_motion": 0.0},
    "no size term (w_size 0)": {"w_size": 0.0},
    "no coasting (coast 0)": {"coast": 0},
    "no whole-frame re-acquire": {"reacquire_after": 10**9},
    "no presence smoothing (decay 0)": {"presence_decay": 0.0},
    "no velocity (gain 0)": {"velocity_gain": 0.0},
    "no template update (lr 0)": {"template_lr": 0.0},
    "no search-radius growth": {"radius_growth": 0.0},
}
TUNED = ("accept", "present", "presence_decay", "coast", "reacquire_after", "radius", "radius_growth",
         "w_motion", "w_app", "w_size", "score_power", "velocity_gain")
FACTORS = (0.5, 0.75, 0.9, 1.1, 1.25, 1.5)
_G = {}


def _init(name):
    root, att = SETS[name]
    seqs = load_split(root, att if att.exists() else None)
    if os.environ.get("LIMIT"):
        seqs = seqs[: int(os.environ["LIMIT"])]
    _G.update(seqs=seqs, variant=variant_for(seqs), cache=D / "cache/a410_s10_ft" / root.parent.name / root.name)


def _one(args):
    k, overrides = args
    s = _G["seqs"][k]
    cfg = replace(CFG, **overrides)
    boxes, _ = track_cached(s.init_box, load_cache(_G["cache"] / f"{s.name}.npz"), cfg)
    return k, state_accuracy(boxes, s, _G["variant"])


def per_seq(name, configs, workers):
    """configs: {label: overrides} -> {label: np.array of per-sequence SA}, plus sequence names."""
    _init(name)
    n = len(_G["seqs"])
    out = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(name,)) as ex:
        for label, ov in configs.items():
            sa = np.zeros(n)
            for k, v in ex.map(_one, [(k, ov) for k in range(n)], chunksize=4):
                sa[k] = v
            out[label] = sa
            print(name, label, round(100 * sa.mean(), 2), flush=True)
    return out, [s.name for s in _G["seqs"]]


def paired(a, b, B=10_000, seed=0):
    d = 100 * (a - b)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    return {"diff_mSA": round(float(d.mean()), 2), "ci95": [round(float(np.quantile(bs, q)), 2) for q in (0.025, 0.975)],
            "wins": int((d > 1e-9).sum()), "losses": int((d < -1e-9).sum())}


def ablation(w):
    res = {}
    for name in SETS:
        sa, names = per_seq(name, {"frozen": {}} | OFF, w)
        res[name] = {"sequences": len(names), "frozen_mSA": round(100 * sa["frozen"].mean(), 2),
                     "off": {k: {"mSA": round(100 * sa[k].mean(), 2), "vs_frozen": paired(sa[k], sa["frozen"])} for k in OFF}}
    return {"what": "each tracker part off one at a time, other settings frozen", "rows": res}


def sensitivity(w):
    res = {}
    for name in SETS:
        cfgs = {"frozen": {}}
        for k in TUNED:
            v0 = getattr(CFG, k)
            for f in FACTORS:
                v = v0 * f
                v = int(round(v)) if isinstance(v0, int) else (min(v, 1.0) if k in ("accept", "present", "presence_decay", "velocity_gain") else v)
                cfgs[f"{k} x{f}"] = {k: v}
        sa, names = per_seq(name, cfgs, w)
        res[name] = {"sequences": len(names), "frozen_mSA": round(100 * sa["frozen"].mean(), 2),
                     "moved": {k: {"value": list(cfgs[k].values())[0], "mSA": round(100 * sa[k].mean(), 2),
                                   "vs_frozen": paired(sa[k], sa["frozen"])} for k in cfgs if k != "frozen"}}
    return {"what": "sensitivity only; the frozen settings are not changed by this", "factors": FACTORS, "rows": res}


def breakdown(w):
    sa, names = per_seq("AntiUAV410_test", {"frozen": {}}, w)
    ours = dict(zip(names, sa["frozen"]))
    sd = json.loads((REPO / "results/baselines/siamdt_test.json").read_text())["per_sequence_SA"]
    common = [n for n in names if n in sd]
    seqs = {s.name: s for s in _G["seqs"]}
    def size(s):
        b = [np.sqrt(max(r[2], 0) * max(r[3], 0)) for i, r in enumerate(s.boxes) if s.visible(i)]
        return float(np.median(b)) if b else 0.0
    rows = {"attributes": {}, "target_size_px": {}}
    def cmp(sel):
        a, b = np.array([ours[n] for n in sel]), np.array([sd[n] for n in sel])
        return {"sequences": len(sel), "ours_mSA": round(100 * a.mean(), 2), "siamdt_mSA": round(100 * b.mean(), 2), "ours_minus_siamdt": paired(a, b)}
    rows["all"] = cmp(common)
    atts = sorted({k for n in common for k, v in seqs[n].attributes.items()})
    for k in atts:
        sel = [n for n in common if seqs[n].attributes.get(k)]
        if sel:
            rows["attributes"][k] = cmp(sel)
    sizes = {n: size(seqs[n]) for n in common}
    for lo, hi in ((0, 8), (8, 16), (16, 32), (32, 1e9)):
        sel = [n for n in common if lo <= sizes[n] < hi]
        if sel:
            rows["target_size_px"][f"{lo}-{hi if hi < 1e9 else 'up'}"] = cmp(sel)
    worst = sorted(common, key=lambda n: ours[n])[:10]
    rows["worst10"] = [{"sequence": n, "ours_SA": round(100 * ours[n], 2), "siamdt_SA": round(100 * sd[n], 2), "size_px": round(sizes[n], 1),
                        "attributes": [k for k, v in seqs[n].attributes.items() if v]} for n in worst]
    return {"what": "ours vs SiamDT per sequence, A410 test", "sequences_compared": len(common), "rows": rows}


if __name__ == "__main__":
    job = sys.argv[1]
    w = int(os.environ.get("CPU_WORKERS", 6))
    out = {"ablation": "ablation.json", "sensitivity": "settings_sensitivity.json", "breakdown": "breakdown_vs_siamdt.json"}[job]
    p = REPO / "results/paper-checks" / out
    if p.exists() and "--force" not in sys.argv:
        print("exists, skipped:", p); sys.exit(0)
    res = {"ablation": ablation, "sensitivity": sensitivity, "breakdown": breakdown}[job](w)
    res["doc"] = __doc__.replace("\n", " ")
    p.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", p)

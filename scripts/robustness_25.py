"""Tracker robustness to worse detections, 25 seeds (after-the-fact extension of k2; changes no headline or setting).

    python scripts/robustness_25.py   -> results/paper-checks/robustness_damaged_detections_25seeds.json

Same everything as scripts/robustness.py (docs/prereg_cpu_k2_k4.md): Anti-UAV410 test and CST Anti-UAV test,
cache a410_s10_ft, frozen configs/tracker_tuned.json, the same damages, the same random stream per (seed, damage
index, sequence index). Only the seed count changes: 0-24 instead of 0-9, for tighter seed ranges.
Check before the new seeds count: seeds 0-9, summarised with the same code, must reproduce every number in
results/paper-checks/robustness_damaged_detections.json exactly; otherwise the run stops and writes nothing.
Resumable: one row per (set, sequence, damage, seed) in ~/local/cpu_work/robustness_25/rows.jsonl.
Robustness only: the frozen settings do not change whatever it shows.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import cpu_analyses as ca  # noqa: E402
import robustness as rb  # noqa: E402

SEEDS = range(25)
SAVED = REPO / "results/paper-checks/robustness_damaged_detections.json"
OUT = Path(os.environ.get("ROBUST25_OUT", REPO / "results/paper-checks/robustness_damaged_detections_25seeds.json"))
ROWS = Path.home() / "local/cpu_work/robustness_25/rows.jsonl"


def summarise(sa):
    """sa: (damages, seeds, sequences) -> rows dict, the same code path as robustness.main."""
    sa = sa.copy()
    sa[0, :, :] = sa[0, 0, :]
    base = sa[0, 0]
    rows = {}
    for di, (kind, v) in enumerate(rb.DAMAGES):
        per = sa[di].mean(0)
        by_seed = 100 * sa[di].mean(1)
        rows[f"{kind} {v}" if kind != "none" else "undamaged"] = {
            "mSA": round(100 * float(per.mean()), 2), "ci95_over_sequences": rb.boot_mean(per),
            "seed_min": round(float(by_seed.min()), 2), "seed_max": round(float(by_seed.max()), 2),
            "vs_undamaged": ca.paired(per, base)}
    return rows


def main():
    w = int(os.environ.get("CPU_WORKERS", 6))
    if OUT.exists() and "--force" not in sys.argv:
        print("exists, skipped:", OUT); return
    saved = json.loads(SAVED.read_text())
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if ROWS.exists():
        for line in ROWS.read_text().splitlines():
            if line.strip():
                r = json.loads(line); done[(r["set"], r["k"], r["di"], r["seed"])] = r["sa"]
    res = {"doc": __doc__.replace("\n", " "), "seeds": len(SEEDS), "rows": {}, "seed0_9_check": {}}
    for name in ca.SETS:
        ca._init(name)
        n = len(ca._G["seqs"])
        jobs = [(k, 0, 0) for k in range(n)] + [(k, di, s) for di in range(1, len(rb.DAMAGES)) for s in SEEDS for k in range(n)]
        jobs.sort(key=lambda j: (j[2] >= 10, j[2], j[1], j[0]))   # seeds 0-9 first
        todo = [j for j in jobs if (name, *j) not in done]
        print(f"{name}: {len(todo)} of {len(jobs)} runs to do, {w} workers", flush=True)
        if todo:
            with ProcessPoolExecutor(w, initializer=ca._init, initargs=(name,)) as ex, ROWS.open("a") as fh:
                for i, (k, di, s, v) in enumerate(ex.map(rb._one, todo, chunksize=8), 1):
                    fh.write(json.dumps({"set": name, "k": k, "di": di, "seed": s, "sa": v}) + "\n"); fh.flush()
                    done[(name, k, di, s)] = v
                    if i % 500 == 0:
                        print(f"  {name} {i}/{len(todo)}", flush=True)
        sa = np.full((len(rb.DAMAGES), len(SEEDS), n), np.nan)
        for (st, k, di, s), v in done.items():
            if st == name and s in SEEDS:
                sa[di, s, k] = v
        ten = summarise(sa[:, :10])
        ok = ten == saved["rows"][name]["damages"] and n == saved["rows"][name]["sequences"]
        res["seed0_9_check"][name] = {"reproduces_saved_10_seed_rows": ok}
        if not ok:
            bad = [k for k in ten if ten[k] != saved["rows"][name]["damages"].get(k)]
            raise SystemExit(f"{name}: seeds 0-9 do not reproduce {SAVED.name}: {bad}")
        res["rows"][name] = {"sequences": n, "damages": summarise(sa)}
        for k, v in res["rows"][name]["damages"].items():
            print(name, k, v["mSA"], v["seed_min"], v["seed_max"], flush=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

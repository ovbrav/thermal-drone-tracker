"""Seed table for the detector + tracker: the released run (seed 1) and the repeat seeds from scripts/seed_runs.sh.

Every number comes from the untouched official toolkits (Anti-UAV410, CST Anti-UAV). Per seed: test mSA on both
sets, then mean, sample sd and min-max over seeds, and a per-sequence paired comparison with SiamDT's released
Anti-UAV410 results (mean difference, wins/losses, and a 95% bootstrap interval over sequences).

    python scripts/seed_summary.py --out results/seeds/seeds.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

D = Path(os.environ.get("TDT_DATA", Path.home() / "datasets/thermal-drone-tracker"))
SIAMDT = D / "raw/a410_tracking_results/tracking_results/Trained_with_antiuav410/SiamDT"
TOOLKITS = {"AntiUAV410": ("Anti-UAV410", "ExperimentAntiUAV410"), "CST-AntiUAV": ("CST-Anti-UAV", "ExperimentCSTAntiUAV")}


def official_per_sequence(ds: str, res_dir: Path) -> dict[str, float]:
    folder, cls = TOOLKITS[ds]
    tk = D / "_toolkits" / folder
    cwd = os.getcwd()
    sys.path.insert(0, str(tk))
    os.chdir(tk)
    try:
        for m in [m for m in sys.modules if m.split(".")[0] in ("experiments", "datasets", "utils")]:
            del sys.modules[m]
        exp = getattr(__import__("experiments"), cls)
        with contextlib.redirect_stdout(io.StringIO()):
            e = exp(root_dir=str(D / "raw" / ds), subset="test")
        out = {}
        for name, (_, label) in zip(e.dataset.seq_names, e.dataset, strict=True):
            with open(res_dir / f"{name}.txt") as f:
                out[name] = float(e.eval(json.load(f)["res"], label))
        return out
    finally:
        os.chdir(cwd)
        sys.path.remove(str(tk))


def runs() -> dict[str, dict[str, Path]]:
    out = {"seed 1 (released, a410_s10_ft)": {ds: Path(f"results/a410_s10_ft/{ds}/test/tracker_tuned").resolve() for ds in TOOLKITS}}
    for k in range(2, 10):
        pick = D / f"runs/a410_s10_seed{k}/picked.txt"
        if pick.exists():
            use = pick.read_text().strip()
            out[f"seed {k} ({use})"] = {ds: Path(f"results/{use}/{ds}/test/tracker_tuned_seed{k}").resolve() for ds in TOOLKITS}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/seeds/seeds.json"))
    a = ap.parse_args(argv)
    siam = official_per_sequence("AntiUAV410", SIAMDT)
    table, per_seq = {}, {}
    for label, dirs in runs().items():
        table[label] = {}
        for ds, d in dirs.items():
            if not (d / "report.json").exists() and not any(d.glob("*.txt")):
                table[label][ds] = None
                continue
            sa = official_per_sequence(ds, d)
            per_seq[(label, ds)] = sa
            table[label][ds] = round(100 * float(np.mean(list(sa.values()))), 2)
    summary = {}
    for ds in TOOLKITS:
        v = [t[ds] for t in table.values() if t.get(ds) is not None]
        summary[ds] = {
            "seeds": len(v),
            "mean": round(float(np.mean(v)), 2) if v else None,
            "sd": round(float(np.std(v, ddof=1)), 2) if len(v) > 1 else None,
            "min": min(v) if v else None,
            "max": max(v) if v else None,
        }
    rng = np.random.default_rng(0)
    paired = {}
    for (label, ds), sa in per_seq.items():
        if ds != "AntiUAV410":
            continue
        names = sorted(set(sa) & set(siam))
        diff = np.array([sa[n] - siam[n] for n in names]) * 100
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        paired[label] = {
            "sequences": len(names),
            "mean_difference_points": round(float(diff.mean()), 2),
            "ci95": np.percentile(boot, [2.5, 97.5]).round(2).tolist(),
            "wins": int((diff > 0).sum()),
            "losses": int((diff < 0).sum()),
            "ties": int((diff == 0).sum()),
        }
    out = {
        "note": "Official-toolkit test mSA per seed; every seed after 1 repeats the released recipe with a new seed, "
        "model picked on val, tracker retuned on val only, test and CST tracked once each.",
        "siamdt_anti_uav410_official": round(100 * float(np.mean(list(siam.values()))), 2),
        "per_seed": table,
        "over_seeds": summary,
        "paired_vs_siamdt_anti_uav410": paired,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("per_seed", "over_seeds", "siamdt_anti_uav410_official")}))


if __name__ == "__main__":
    main()

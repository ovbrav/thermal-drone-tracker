"""Re-score the ReSeT code release (github.com/JasherSU/ReSeT) on the Anti-UAV410 test set and compare it with ours.

ReSeT ships one text file per test sequence, a box (x, y, w, h) on every frame. The official rule then
reduces to: IoU on frames where the drone is visible, 0 on frames where it is absent, and frames marked
visible but with no box are skipped. True boxes come from annos/test in the official toolkit repository;
how many frames count per sequence comes from results/paper-checks/split.json, which was made with the
official labels. No images are needed.

    python scripts/rescore_reset.py --reset ReSeT --toolkit Anti-UAV410 --out results/baselines/reset_test.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tdt.metrics import iou_xywh


def read_boxes(path: Path) -> list[list[float]]:
    return [[float(v) for v in line.replace(",", " ").split()] for line in path.read_text().splitlines()]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reset", type=Path, required=True, help="clone of JasherSU/ReSeT")
    ap.add_argument("--toolkit", type=Path, required=True, help="clone of HwangBo94/Anti-UAV410")
    ap.add_argument("--split", type=Path, default=Path("results/paper-checks/split.json"))
    ap.add_argument("--out", type=Path, default=Path("results/baselines/reset_test.json"))
    a = ap.parse_args(argv)

    ours = json.loads(a.split.read_text())["ours_tracker_tuned"]["per_sequence"]
    names = sorted(ours)
    gt = {n: read_boxes(a.toolkit / "annos/test" / f"{n}.txt") for n in names}
    our_sa = np.array([(o["visible_frames"] * (o["mean_iou_visible"] or 0)
                        + o["absent_frames"] * (o["absent_no_box_fraction"] or 0))
                       / (o["visible_frames"] + o["absent_frames"]) for o in (ours[n] for n in names)])
    our_iou = np.array([ours[n]["mean_iou_visible"] for n in names])

    def ci(x: np.ndarray) -> list[float]:
        idx = np.random.default_rng(0).integers(0, len(x), (10_000, len(x)))
        return [round(float(v), 2) for v in np.percentile(100 * x[idx].mean(1), [2.5, 97.5])]

    out = {"source": "https://github.com/JasherSU/ReSeT", "split": "Anti-UAV410 test", "sequences": len(names),
           "note": "Released result files, a box on every frame. Scored with the official SA rule.", "trackers": {}}
    for d in sorted((a.reset / "predictions/AntiUAV410").glob("*/*")):
        sa, iou = [], []
        for n in names:
            pred = read_boxes(d / f"{n}.txt")
            if len(pred) != len(gt[n]) or any(len(p) != 4 for p in pred):
                raise ValueError(f"{d}/{n}: expected one box on each of {len(gt[n])} frames")
            total = sum(iou_xywh(p, g) for p, g in zip(pred, gt[n], strict=True) if len(g) == 4 and sum(g) > 0)
            vis, absent = ours[n]["visible_frames"], ours[n]["absent_frames"]
            sa.append(total / (vis + absent))
            iou.append(total / vis)
        sa, iou = np.array(sa), np.array(iou)
        out["trackers"][f"{d.parent.name}/{d.name}"] = {
            "mSA": round(100 * float(sa.mean()), 2), "mSA_ci95": ci(sa),
            "mean_iou_visible": round(100 * float(iou.mean()), 2),
            "minus_ours_mSA": round(100 * float((sa - our_sa).mean()), 2), "minus_ours_mSA_ci95": ci(sa - our_sa),
            "minus_ours_iou_visible": round(100 * float((iou - our_iou).mean()), 2),
            "minus_ours_iou_visible_ci95": ci(iou - our_iou),
            "sequences_better_than_ours": int((sa > our_sa).sum()),
        }
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["trackers"].items():
        print(f"{k:24s} {v['mSA']:6.2f}  minus ours {v['minus_ours_mSA']:+.2f} {v['minus_ours_mSA_ci95']}")


if __name__ == "__main__":
    main()

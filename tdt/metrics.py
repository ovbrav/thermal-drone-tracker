"""State accuracy (SA) and mean state accuracy (mSA), written to match the official toolkits line for line.

Per frame, for one sequence (Anti-UAV410 toolkit, experiments/anti_uav.py, ExperimentAntiUAV410.eval):
  * drone visible (exist = 1, box present): score = IoU(prediction, truth), or 0 if no box was predicted
  * drone visible but its box is missing or all zeros: the frame is skipped
  * drone absent (exist = 0): score = 1 if the tracker predicted no box, else 0
SA = mean over the counted frames, including frame 1. mSA = mean of SA over sequences (not over frames).

The two toolkits differ in one detail: Anti-UAV410 also accepts a one-element prediction as "absent";
CST Anti-UAV accepts only an empty one. Neither adds the extra penalty term used in some Anti-UAV
challenge years, so neither does this file. scripts/verify_official.sh re-scores our result files with
the untouched official code, which stays the source of truth for any number we publish.

Result files use the toolkits' JSON form, {"res": [[x, y, w, h], [], ...]}, one entry per frame, so an
absent frame can be written as [] (the plain-text form cannot express that).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tdt.data import ATTRIBUTES, Sequence

VARIANTS = ("antiuav410", "cst")


def iou_xywh(a, b) -> float:
    """Same arithmetic as the toolkit's iou(): no +1 pixel convention, 0 when the boxes do not overlap."""
    x0a, y0a, wa, ha = map(float, a)
    x0b, y0b, wb, hb = map(float, b)
    ox0, oy0 = max(x0a, x0b), max(y0a, y0b)
    ox1, oy1 = min(x0a + wa, x0b + wb), min(y0a + ha, y0b + hb)
    if ox1 - ox0 <= 0 or oy1 - oy0 <= 0:
        return 0.0
    inter = (ox1 - ox0) * (oy1 - oy0)
    return inter / (wa * ha + wb * hb - inter)


def predicted_absent(pred, variant: str) -> bool:
    n = len(pred)
    return n == 0 or (variant == "antiuav410" and n == 1)


def frame_scores(preds: list, seq: Sequence, variant: str = "antiuav410") -> list[tuple[int, str, float]]:
    """-> [(frame index, kind, score)], kind in {"visible", "absent"}; skipped frames are left out."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    out = []
    for i, (pred, gt, ex) in enumerate(zip(preds, seq.boxes, seq.exist)):
        if not ex:
            out.append((i, "absent", 1.0 if predicted_absent(pred, variant) else 0.0))
            continue
        if len(gt) < 4 or sum(gt) == 0:
            continue
        out.append((i, "visible", iou_xywh(pred, gt) if len(pred) == 4 else 0.0))
    return out


def state_accuracy(preds: list, seq: Sequence, variant: str = "antiuav410") -> float:
    if len(preds) != len(seq):
        raise ValueError(f"{seq.name}: {len(preds)} predictions for {len(seq)} frames")
    s = [x[2] for x in frame_scores(preds, seq, variant)]
    return float(np.mean(s)) if s else float("nan")


def breakdown(preds: list, seq: Sequence, variant: str = "antiuav410") -> dict:
    """Where the SA points were lost: the raw material for the failure analysis."""
    fs = frame_scores(preds, seq, variant)
    vis = [s for _, k, s in fs if k == "visible"]
    ab = [s for _, k, s in fs if k == "absent"]
    missed = sum(1 for i, k, _ in fs if k == "visible" and len(preds[i]) != 4)
    return {
        "sa": float(np.mean([s for *_, s in fs])) if fs else float("nan"),
        "frames": len(fs), "visible_frames": len(vis), "absent_frames": len(ab),
        "mean_iou_visible": float(np.mean(vis)) if vis else float("nan"),
        "absent_accuracy": float(np.mean(ab)) if ab else float("nan"),
        "missed_frames": missed,                                   # drone visible, tracker said absent
        "false_alarm_frames": int(sum(1 for s in ab if s == 0)),   # drone absent, tracker drew a box
        "low_iou_frames": int(sum(1 for s in vis if 0 < s < 0.5)),
        "wrong_object_frames": int(sum(1 for i, k, s in fs if k == "visible" and s == 0 and len(preds[i]) == 4)),
    }


def mean_state_accuracy(results: dict[str, list], seqs: list[Sequence], variant: str = "antiuav410") -> dict:
    """results: sequence name -> per-frame predictions. Returns overall mSA plus mSA per attribute.

    The toolkit plots per-attribute success curves; per-attribute mSA is our addition, computed the same
    way as the overall number (mean of SA over the sequences that carry the attribute)."""
    per_seq = {}
    for seq in seqs:
        if seq.name not in results:
            raise KeyError(f"no result for sequence {seq.name}")
        per_seq[seq.name] = state_accuracy(results[seq.name], seq, variant)
    out = {"variant": variant, "sequences": len(seqs), "mSA": float(np.mean(list(per_seq.values()))), "per_attribute": {}}
    for att in ATTRIBUTES:
        names = [s.name for s in seqs if s.attributes.get(att)]
        if names:
            out["per_attribute"][att] = {"mSA": float(np.mean([per_seq[n] for n in names])), "sequences": len(names)}
    out["per_sequence"] = per_seq
    return out


def write_results(path: Path, preds: list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = [[round(float(v), 3) for v in p] if len(p) == 4 else [] for p in preds]
    path.write_text(json.dumps({"res": clean}))


def read_results(path: Path) -> list:
    return json.loads(Path(path).read_text())["res"]

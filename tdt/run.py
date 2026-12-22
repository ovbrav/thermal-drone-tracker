"""Track a whole split from cached detections, write toolkit-format results, and score them.

    python -m tdt.run --root ~/datasets/AntiUAV410 --split val  --cache a410_s10 --config configs/tracker_tuned.json
    python -m tdt.run --root ~/datasets/CST-AntiUAV --split test --cache a410_s10 --config ...   # no CST training

Writes results/<cache>/<dataset>/<split>/<tag>/<sequence>.txt (JSON {"res": [...]}, the form both official
toolkits read) and report.json next to them:
  * mSA overall and per attribute (attribute files from the Anti-UAV410 toolkit, if --att-dir is given)
  * where points were lost: missed frames, false-alarm frames, wrong-object frames, low-IoU frames
  * false alarms per 1,000 drone-absent frames, raw detector vs tracker, overall and on the
    dynamic-background-clutter (DBC) sequences, which is where birds and clouds live
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tdt.data import detect_flavour, load_split
from tdt.detect import ROOT, load_cache
from tdt.metrics import breakdown, mean_state_accuracy, write_results
from tdt.tracker import TrackerConfig, track_cached


def load_config(path: Path | None) -> TrackerConfig:
    if not path:
        return TrackerConfig()
    known = TrackerConfig().as_dict()
    raw = json.loads(Path(path).read_text())
    raw = raw.get("tracker", raw)
    unknown = set(raw) - set(known)
    if unknown:
        raise ValueError(f"unknown tracker settings: {sorted(unknown)}")
    return TrackerConfig(**raw)


def variant_for(seqs) -> str:
    """Score with the rules of the toolkit that owns the data (they differ on one-element predictions)."""
    return detect_flavour(json.loads((seqs[0].frames[0].parent / "IR_label.json").read_text()))


def detector_false_alarms(cache: dict, seq, thr: float) -> tuple[int, int]:
    """(absent frames with any detection >= thr, absent frames)."""
    fa = n = 0
    for i in range(cache["n_frames"]):
        if seq.exist[i]:
            continue
        n += 1
        a, b = cache["offsets"][i], cache["offsets"][i + 1]
        fa += int(np.any(cache["scores"][a:b] >= thr))
    return fa, n


def run_split(seqs, cache_dir: Path, cfg: TrackerConfig, variant: str, det_thr: float = 0.5):
    results, details = {}, {}
    det_fa = det_n = 0
    dbc = {"tracker_fa": 0, "detector_fa": 0, "absent": 0}
    for seq in seqs:
        cache = load_cache(cache_dir / f"{seq.name}.npz")
        boxes, presence = track_cached(seq.init_box, cache, cfg)
        results[seq.name] = boxes
        bd = breakdown(boxes, seq, variant)
        f, n = detector_false_alarms(cache, seq, det_thr)
        det_fa, det_n = det_fa + f, det_n + n
        if seq.attributes.get("DBC"):
            dbc["tracker_fa"] += bd["false_alarm_frames"]
            dbc["detector_fa"] += f
            dbc["absent"] += n
        details[seq.name] = bd | {"presence_mean": float(np.mean(presence))}
    return results, details, {"det_fa": det_fa, "absent": det_n, "dbc": dbc}


def summarise(seqs, results, details, fa, variant, det_thr) -> dict:
    rep = mean_state_accuracy(results, seqs, variant)
    tot = {k: int(sum(d[k] for d in details.values())) for k in
           ("frames", "visible_frames", "absent_frames", "missed_frames", "false_alarm_frames",
            "low_iou_frames", "wrong_object_frames")}
    per_k = lambda x, n: round(1000 * x / n, 1) if n else None
    rep["frame_totals"] = tot
    rep["false_alarms_per_1000_absent_frames"] = {
        "tracker": per_k(tot["false_alarm_frames"], tot["absent_frames"]),
        f"detector_at_{det_thr}": per_k(fa["det_fa"], fa["absent"]),
        "dbc_tracker": per_k(fa["dbc"]["tracker_fa"], fa["dbc"]["absent"]),
        f"dbc_detector_at_{det_thr}": per_k(fa["dbc"]["detector_fa"], fa["dbc"]["absent"]),
        "absent_frames": fa["absent"], "dbc_absent_frames": fa["dbc"]["absent"],
    }
    rep["per_sequence_detail"] = details
    return rep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--cache", required=True, help="cache name used with tdt.detect")
    ap.add_argument("--config", type=Path, default=None, help="tracker settings JSON (default: built-in)")
    ap.add_argument("--tag", default=None, help="results sub-folder (default: config file stem or 'default')")
    ap.add_argument("--att-dir", type=Path, default=None, help="toolkit annos/<split>/att folder")
    ap.add_argument("--det-thr", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cache-root", type=Path, default=ROOT / "cache")
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args(argv)
    seqs = load_split(a.root / a.split, a.att_dir)
    if a.limit:
        seqs = seqs[: a.limit]
    variant = variant_for(seqs)
    cfg = load_config(a.config)
    tag = a.tag or (a.config.stem if a.config else "default")
    cache_dir = a.cache_root / a.cache / a.root.name / a.split
    results, details, fa = run_split(seqs, cache_dir, cfg, variant, a.det_thr)
    out = a.out / a.cache / a.root.name / a.split / tag
    for name, boxes in results.items():
        write_results(out / f"{name}.txt", boxes)
    rep = summarise(seqs, results, details, fa, variant, a.det_thr) | {"tracker": cfg.as_dict()}
    (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(f"{a.root.name}/{a.split} [{variant}] mSA {100 * rep['mSA']:.2f} over {rep['sequences']} sequences -> {out}")
    for k, v in rep["per_attribute"].items():
        print(f"  {k:>4} {100 * v['mSA']:6.2f}  ({v['sequences']} seq)")
    print("  false alarms /1000 absent frames:", json.dumps(rep["false_alarms_per_1000_absent_frames"]))


if __name__ == "__main__":
    main()

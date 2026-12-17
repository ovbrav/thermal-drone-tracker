"""Check the C++ tracker against the Python tracker on the same cached detections.

    python cpp/scripts/cpp_parity.py --root ~/datasets/AntiUAV410 --split val \
        --cache ~/datasets/thermal-drone-tracker/cache/a410_s10_ft/AntiUAV410/val \
        --config configs/tracker_tuned.json --bin cpp/build/tdt_track_cached --work /tmp/parity

Runs both trackers on every sequence, scores both with tdt.metrics (the code that matches the official
toolkit), and compares them frame by frame: same absent/present call, and box difference after the
3-decimal rounding that result files use. Writes <work>/parity.json and exits non-zero on a mismatch
larger than --tol mSA points.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for the tdt package
from tdt.data import load_split
from tdt.detect import load_cache
from tdt.metrics import mean_state_accuracy, read_results, write_results
from tdt.run import load_config, variant_for
from tdt.tracker import track_cached

sys.path.insert(0, str(Path(__file__).resolve().parent))
from npz_to_tdc import write_tdc  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--bin", type=Path, required=True, help="tdt_track_cached executable")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tol", type=float, default=0.05, help="allowed mSA difference, in points")
    a = ap.parse_args(argv)
    seqs = load_split(a.root / a.split)
    if a.limit:
        seqs = seqs[: a.limit]
    variant = variant_for(seqs)
    cfg = load_config(a.config)
    tdc, py_dir, cpp_dir = a.work / "tdc", a.work / "python", a.work / "cpp"
    py = {}
    for seq in seqs:
        cache = load_cache(a.cache / f"{seq.name}.npz")
        write_tdc(tdc / f"{seq.name}.tdc", cache, seq.init_box)
        boxes, _ = track_cached(seq.init_box, cache, cfg)
        write_results(py_dir / f"{seq.name}.txt", boxes)
        py[seq.name] = read_results(py_dir / f"{seq.name}.txt")
    cmd = [str(a.bin), "--cache-dir", str(tdc), "--out", str(cpp_dir)]
    if a.config:
        cmd += ["--config", str(a.config)]
    run = subprocess.run(cmd, check=True, capture_output=True, text=True)
    cpp = {s.name: read_results(cpp_dir / f"{s.name}.txt") for s in seqs}

    frames = same_call = 0
    max_diff, diff_frames, worst = 0.0, 0, []
    for s in seqs:
        a_, b_ = py[s.name], cpp[s.name]
        assert len(a_) == len(b_), s.name
        seq_bad = 0
        for p, c in zip(a_, b_):
            frames += 1
            if (len(p) == 4) != (len(c) == 4):
                seq_bad += 1
                continue
            same_call += 1
            if len(p) == 4:
                d = float(np.max(np.abs(np.subtract(p, c))))
                max_diff = max(max_diff, d)
                if d > 0.0015:  # beyond the 3-decimal rounding
                    seq_bad += 1
        diff_frames += seq_bad
        if seq_bad:
            worst.append((seq_bad, s.name))
    m_py = mean_state_accuracy(py, seqs, variant)["mSA"]
    m_cpp = mean_state_accuracy(cpp, seqs, variant)["mSA"]
    rep = {
        "split": a.split, "sequences": len(seqs), "frames": frames, "variant": variant,
        "config": str(a.config) if a.config else "default",
        "mSA_python": round(100 * m_py, 4), "mSA_cpp": round(100 * m_cpp, 4),
        "mSA_diff_points": round(100 * (m_cpp - m_py), 4),
        "frames_same_present_absent_call": same_call,
        "frames_differing": diff_frames,
        "max_box_diff_px_on_agreeing_frames": round(max_diff, 4),
        "sequences_with_differences": [n for _, n in sorted(worst, reverse=True)],
        "cpp_tool_output": run.stdout.strip(),
    }
    a.work.mkdir(parents=True, exist_ok=True)
    (a.work / "parity.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "sequences_with_differences"}, indent=1))
    ok = abs(rep["mSA_diff_points"]) <= a.tol
    print("PARITY OK" if ok else "PARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

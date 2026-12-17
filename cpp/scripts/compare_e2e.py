"""Compare the end-to-end C++ tracker (tdt_track) with the Python pipeline on the same sequences.

    python cpp/scripts/compare_e2e.py --root ~/datasets/AntiUAV410 --split val \
        --cpp-results results/cpp/val_e2e --cpp-tdc results/cpp/val_e2e_tdc \
        --cache ~/datasets/thermal-drone-tracker/cache/a410_s10_ft/AntiUAV410/val \
        --config configs/tracker_tuned.json --out results/cpp/val_e2e/compare.json

For the sequences (and frames) the C++ run covered, reports:
  * mSA of the C++ results and of the Python tracker on the Python detection caches, scored by tdt.metrics
  * detector agreement, frame by frame: top detection box and score, detections above 0.5
  * camera-shift and appearance-patch agreement
The Python caches came from the PyTorch model; the C++ run uses the ONNX export through ONNX Runtime,
so small numeric differences are expected. This measures how small.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for the tdt package
from tdt.data import load_split  # noqa: E402
from tdt.detect import load_cache  # noqa: E402
from tdt.metrics import mean_state_accuracy, read_results  # noqa: E402
from tdt.run import load_config, variant_for  # noqa: E402
from tdt.tracker import track_cached  # noqa: E402


def read_tdc(path: Path) -> dict:
    b = path.read_bytes()
    assert b[:4] == b"TDC1", path
    nf, nd = np.frombuffer(b, "<i4", 2, 4)
    o = 12
    def take(dt, n, shape):
        nonlocal o
        a = np.frombuffer(b, dt, n, o).reshape(shape)
        o += a.nbytes
        return a
    c = {"n_frames": int(nf), "offsets": take("<i8", nf + 1, (-1,)), "boxes": take("<f4", nd * 4, (-1, 4)),
         "scores": take("<f4", nd, (-1,)), "patches": take("<f4", nd * 256, (-1, 16, 16)),
         "shifts": take("<f4", nf * 2, (-1, 2)), "template": take("<f4", 256, (16, 16))}
    return c


def frame(c, i):
    a, b = c["offsets"][i], c["offsets"][i + 1]
    return c["boxes"][a:b], c["scores"][a:b], c["patches"][a:b]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--cpp-results", type=Path, required=True)
    ap.add_argument("--cpp-tdc", type=Path, default=None)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    all_seqs = {s.name: s for s in load_split(a.root / a.split)}
    names = sorted(p.stem for p in a.cpp_results.glob("*.txt"))
    cfg = load_config(a.config)
    cpp, py, seqs = {}, {}, []
    det = {"frames": 0, "top1_both": 0, "top1_only_one_side": 0, "top1_box_maxdiff_px": [], "top1_score_absdiff": [],
           "n_above_0.5_equal": 0, "shift_absdiff_px": [], "top1_patch_maxdiff": []}
    for name in names:
        res = read_results(a.cpp_results / f"{name}.txt")
        n = len(res)
        full = all_seqs[name]
        seq = dataclasses.replace(full, frames=full.frames[:n], boxes=full.boxes[:n], exist=full.exist[:n])
        cache = load_cache(a.cache / f"{name}.npz")
        boxes, _ = track_cached(seq.init_box, cache, cfg)  # causal, so the first n frames are unaffected
        cpp[name], py[name] = res, [[round(float(v), 3) for v in b] if len(b) == 4 else [] for b in boxes[:n]]
        seqs.append(seq)
        if a.cpp_tdc and (a.cpp_tdc / f"{name}.tdc").exists():
            c = read_tdc(a.cpp_tdc / f"{name}.tdc")
            for i in range(1, n):
                bc, sc, pc = frame(c, i)
                bp, sp, pp = frame(cache, i)
                det["frames"] += 1
                det["n_above_0.5_equal"] += int((sc >= 0.5).sum() == (sp >= 0.5).sum())
                det["shift_absdiff_px"].append(float(np.max(np.abs(c["shifts"][i] - cache["shifts"][i]))))
                if len(bc) and len(bp):
                    det["top1_both"] += 1
                    det["top1_box_maxdiff_px"].append(float(np.max(np.abs(bc[0] - bp[0]))))
                    det["top1_score_absdiff"].append(float(abs(sc[0] - sp[0])))
                    det["top1_patch_maxdiff"].append(float(np.max(np.abs(pc[0] - pp[0].astype(np.float32)))))
                elif len(bc) or len(bp):
                    det["top1_only_one_side"] += 1
    variant = variant_for(seqs)
    m_cpp = mean_state_accuracy(cpp, seqs, variant)
    m_py = mean_state_accuracy(py, seqs, variant)
    same = sum((len(p) == 4) == (len(c) == 4) for n in names for p, c in zip(py[n], cpp[n]))
    frames = sum(len(cpp[n]) for n in names)
    def summary(v):
        return {"median": float(np.median(v)), "p99": float(np.percentile(v, 99)), "max": float(np.max(v))} if v else None
    rep = {
        "split": a.split, "sequences": len(seqs), "frames": frames, "variant": variant,
        "mSA_cpp_end_to_end": round(100 * m_cpp["mSA"], 3), "mSA_python_cached": round(100 * m_py["mSA"], 3),
        "mSA_diff_points": round(100 * (m_cpp["mSA"] - m_py["mSA"]), 3),
        "frames_same_present_absent_call": same,
        "per_sequence_sa": {n: {"cpp": round(100 * m_cpp["per_sequence"][n], 2),
                                "python": round(100 * m_py["per_sequence"][n], 2)} for n in names},
    }
    if det["frames"]:
        rep["detector"] = {
            "frames": det["frames"], "frames_top1_on_both_sides": det["top1_both"],
            "frames_top1_on_one_side_only": det["top1_only_one_side"],
            "frames_same_count_above_0.5": det["n_above_0.5_equal"],
            "top1_box_maxdiff_px": summary(det["top1_box_maxdiff_px"]),
            "top1_score_absdiff": summary(det["top1_score_absdiff"]),
            "camera_shift_absdiff_px": summary(det["shift_absdiff_px"]),
            "top1_patch_maxdiff": summary(det["top1_patch_maxdiff"]),
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "per_sequence_sa"}, indent=1))


if __name__ == "__main__":
    main()

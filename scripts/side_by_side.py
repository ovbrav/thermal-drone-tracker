"""Side-by-side clips, our tracker vs SiamDT, on 6 Anti-UAV410 test sequences (k4).

    python scripts/side_by_side.py --out-dir ~/local/cpu_work/side_by_side

Fixed in docs/prereg_cpu_k2_k4.md (2026-12-22) before running. Sequences picked by score only: the 3 with
our biggest per-sequence SA gain over SiamDT and the 3 with our biggest loss (ours: re-run from cache
a410_s10_ft with configs/tracker_tuned.json, the scored system; SiamDT: its released result files under
raw/a410_tracking_results/tracking_results/Trained_with_antiuav410/SiamDT, read as x,y,w,h like
results/baselines/siamdt_test.json). In each sequence the clip is the 10 s window (250 frames) with the
largest (gain) or smallest (loss) sum of per-frame score differences, ours minus SiamDT, scored by
tdt.metrics.frame_scores. Each panel uses tdt.demo.render with the HD demo's settings (scale 3, overlays
scaled 3x, truth box shown); left ours, right SiamDT (its presence bar shows 1 when it reports a box, 0
when it reports none). Videos stay outside git.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from baseline_formats import read_rows  # noqa: E402
from tdt.data import load_split  # noqa: E402
from tdt.demo import render, write_video  # noqa: E402
from tdt.detect import load_cache  # noqa: E402
from tdt.metrics import frame_scores, state_accuracy  # noqa: E402
from tdt.run import load_config  # noqa: E402
from tdt.tracker import track_cached  # noqa: E402

D = Path.home() / "datasets/thermal-drone-tracker"
SIAMDT = D / "raw/a410_tracking_results/tracking_results/Trained_with_antiuav410/SiamDT"


def best_window(d, n, sign):
    if len(d) <= n:
        return 0
    c = np.r_[0, np.cumsum(d)]
    sums = c[n:] - c[:-n]
    return int(np.argmax(sign * sums))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "local/cpu_work/side_by_side")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--dry", action="store_true", help="pick and print only, no video")
    a = ap.parse_args(argv)
    cfg = load_config(REPO / "configs/tracker_tuned.json")
    root = D / "raw/AntiUAV410/test"
    seqs = load_split(root)
    cdir = D / "cache/a410_s10_ft/AntiUAV410/test"
    ours, sd, sa = {}, {}, {}
    for s in seqs:
        miss = []
        b, p = track_cached(s.init_box, load_cache(cdir / f"{s.name}.npz"), cfg, miss)
        ours[s.name] = (b, p, miss)
        f = next((SIAMDT / f"{s.name}{ext}" for ext in (".txt", ".json") if (SIAMDT / f"{s.name}{ext}").exists()), None)
        rows = read_rows(f)
        rows = (rows + [[]] * len(s))[: len(s)]
        sd[s.name] = [r if len(r) == 4 and r[2] > 0 and r[3] > 0 else [] for r in rows]
        sa[s.name] = (state_accuracy(b, s), state_accuracy(sd[s.name], s))
    ref = json.loads((REPO / "results/baselines/siamdt_test.json").read_text())["per_sequence_SA"]
    off = [n_ for n_ in sa if n_ in ref and abs(sa[n_][1] - ref[n_]) > 1e-4]
    print(f"SiamDT SA vs siamdt_test.json: {len(sa) - len(off)} of {len(sa)} match", flush=True)
    if off:
        raise SystemExit(f"SiamDT per-sequence SA differs from results/baselines/siamdt_test.json: {off[:5]}")
    by = {s.name: s for s in seqs}
    order = sorted(sa, key=lambda n: sa[n][0] - sa[n][1])
    picks = [("gain", n) for n in order[::-1][:3]] + [("loss", n) for n in order[:3]]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    n = int(a.fps * a.seconds)
    meta = []
    for kind, name in picks:
        s = by[name]
        b, p, miss = ours[name]
        fo = {i: v for i, _, v in frame_scores(b, s)}
        fs = {i: v for i, _, v in frame_scores(sd[name], s)}
        d = np.array([fo.get(i, 0.0) - fs.get(i, 0.0) for i in range(len(s))])
        st = best_window(d, n, 1 if kind == "gain" else -1)
        if a.dry:
            print(kind, name, [round(100 * v, 2) for v in sa[name]], st, round(float(d[st:st + n].sum()), 2)); continue
        left = render(s, b, p, st, n, a.scale, True, f"OURS  {name}  SA {100 * sa[name][0]:.1f}", cfg.present, miss, a.scale)
        sp = [1.0 if x else 0.0 for x in sd[name]]
        right = render(s, sd[name], sp, st, n, a.scale, True, f"SiamDT  {name}  SA {100 * sa[name][1]:.1f}", None, None, a.scale)
        frames = [np.hstack([l_, r_]) for l_, r_ in zip(left, right)]
        out = a.out_dir / f"{kind}_{name}.mp4"
        write_video(frames, out, a.fps)
        meta.append({"kind": kind, "sequence": name, "ours_SA": round(100 * sa[name][0], 2), "siamdt_SA": round(100 * sa[name][1], 2),
                     "window_start": st, "frames": len(frames), "window_score_diff_sum": round(float(d[st:st + n].sum()), 2), "file": str(out)})
        print(meta[-1], flush=True)
    (a.out_dir / "clips.json").write_text(json.dumps({"doc": __doc__.replace("\n", " "), "clips": meta}, indent=1) + "\n")


if __name__ == "__main__":
    main()

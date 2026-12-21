"""Three checks for the paper, from cached detections and saved result files (no detector run).

  split     mSA split into its two parts, for our frozen results and SiamDT's released results on
            Anti-UAV410 test: per sequence, mean IoU over visible frames (0 when no box) and the
            fraction of drone-absent frames with no box; each averaged over the sequences that have
            such frames. The official mSA mixes both parts per sequence.
  presence  the frozen tracker with presence forced on (present = 0, coast unlimited), so it reports a
            box on every frame: what the absent-frame logic is worth. Result files are written for
            the official toolkits; split numbers as above.
  overlap   pHash of every 10th CST Anti-UAV test frame against the Anti-UAV410 training images
            (a410_s10 COCO train): pairs within Hamming distance 6, and the 10 closest pairs. pHash
            is imagehash.phash's algorithm (32x32 grey, 2-D DCT, 8x8 low band, above median).

    python scripts/paper_checks.py split|presence|overlap --out results/paper-checks
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tdt.data import load_split
from tdt.detect import ROOT, load_cache
from tdt.metrics import frame_scores, mean_state_accuracy, read_results, write_results
from tdt.run import load_config, variant_for
from tdt.tracker import track_cached

D = ROOT
CONFIG = Path("configs/tracker_tuned.json")
CACHE = "a410_s10_ft"
SIAMDT = D / "raw/a410_tracking_results/tracking_results/Trained_with_antiuav410/SiamDT"
OFFICIAL = {"ours_tracker_tuned": 71.02, "SiamDT": 68.19}


def split_numbers(results: dict, seqs, variant: str) -> dict:
    vis, ab, per = [], [], {}
    for seq in seqs:
        fs = frame_scores(results[seq.name], seq, variant)
        v = [s for _, k, s in fs if k == "visible"]
        a = [s for _, k, s in fs if k == "absent"]
        per[seq.name] = {
            "visible_frames": len(v),
            "absent_frames": len(a),
            "mean_iou_visible": float(np.mean(v)) if v else None,
            "absent_no_box_fraction": float(np.mean(a)) if a else None,
        }
        if v:
            vis.append(np.mean(v))
        if a:
            ab.append(np.mean(a))
    return {
        "mSA_ours_code": 100 * mean_state_accuracy(results, seqs, variant)["mSA"],
        "mean_iou_visible": 100 * float(np.mean(vis)),
        "sequences_with_visible_frames": len(vis),
        "absent_no_box_fraction": 100 * float(np.mean(ab)) if ab else None,
        "sequences_with_absent_frames": len(ab),
        "per_sequence": per,
    }


def track(dataset: str, cfg_over: dict | None = None) -> tuple[dict, list, str]:
    seqs = load_split(D / "raw" / dataset / "test")
    variant = variant_for(seqs)
    cfg = load_config(CONFIG)
    for k, v in (cfg_over or {}).items():
        setattr(cfg, k, v)
    cache_dir = D / "cache" / CACHE / dataset / "test"
    return {s.name: track_cached(s.init_box, load_cache(cache_dir / f"{s.name}.npz"), cfg)[0] for s in seqs}, seqs, variant


def save(results: dict, out: Path) -> None:
    for name, boxes in results.items():
        write_results(out / f"{name}.txt", boxes)


def cmd_split(a) -> dict:
    ours, seqs, variant = track("AntiUAV410")
    save(ours, a.work / "frozen/AntiUAV410/test")
    siam = {s.name: read_results(SIAMDT / f"{s.name}.txt") for s in seqs}
    return {
        "check": "split mSA on Anti-UAV410 test (scoring rules of the Anti-UAV410 toolkit)",
        "ours_results": f"tracker {CONFIG} on cache {CACHE}, rewritten to {a.work / 'frozen/AntiUAV410/test'}",
        "siamdt_results": str(SIAMDT),
        "official_toolkit_mSA": OFFICIAL,
        "ours_tracker_tuned": split_numbers(ours, seqs, variant),
        "SiamDT": split_numbers(siam, seqs, variant),
    }


def cmd_presence(a) -> dict:
    over = {"present": 0.0, "coast": 10**9}
    out = {"check": "presence forced on: present = 0, coast unlimited, every other setting frozen",
           "config": str(CONFIG), "overrides": {"present": 0.0, "coast": "1e9"}, "cache": CACHE}
    for ds in ("AntiUAV410", "CST-AntiUAV"):
        res, seqs, variant = track(ds, over)
        dest = a.work / "presence_on" / ds / "test"
        save(res, dest)
        frozen, _, _ = track(ds)
        out[ds] = {
            "result_files": str(dest),
            "variant": variant,
            "presence_on": split_numbers(res, seqs, variant) | {"frames_without_box": sum(len(b) != 4 for r in res.values() for b in r)},
            "frozen": {k: v for k, v in split_numbers(frozen, seqs, variant).items() if k != "per_sequence"},
        }
        out[ds]["presence_on"].pop("per_sequence")
    return out


def phash(path: Path) -> int:
    from PIL import Image
    from scipy.fft import dct

    px = np.asarray(Image.open(path).convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    low = dct(dct(px, axis=0), axis=1)[:8, :8]
    bits = (low > np.median(low)).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def cmd_overlap(a) -> dict:
    t0 = time.time()
    train_dir = D / "coco/a410_s10/train"
    train = sorted(p for p in train_dir.glob("*.jpg"))
    cst = []
    for seq in sorted((D / "raw/CST-AntiUAV/test").iterdir()):
        if seq.is_dir():
            cst += sorted(seq.glob("*.jpg"))[::10]
    ht = np.array([phash(p) for p in train], dtype=np.uint64)
    hc = np.array([phash(p) for p in cst], dtype=np.uint64)
    within, best = 0, []
    pairs_within = []
    for i in range(0, len(hc), 256):
        x = np.bitwise_xor(hc[i : i + 256, None], ht[None, :])
        d = np.unpackbits(x.view(np.uint8).reshape(x.shape + (8,)), axis=-1).sum(-1)
        within += int((d <= 6).sum())
        for r, c in zip(*np.nonzero(d <= 6)):
            pairs_within.append((int(d[r, c]), i + int(r), int(c)))
        flat = np.argsort(d, axis=None)[:10]
        best += [(int(d.flat[k]), i + int(k // d.shape[1]), int(k % d.shape[1])) for k in flat]
    best = sorted(best)[:10]
    name = lambda p: str(p.relative_to(D))  # noqa: E731
    return {
        "check": "pHash near-duplicates, every 10th CST Anti-UAV test frame vs Anti-UAV410 train images",
        "hash": "imagehash.phash algorithm: 32x32 grey (Lanczos), 2-D DCT-II, 8x8 low band, bit = above median",
        "train_images": len(train),
        "cst_test_frames_hashed": len(cst),
        "pairs_compared": len(train) * len(cst),
        "pairs_within_hamming_6": within,
        "cst_frames_with_a_match_within_6": len({c for _, c, _ in pairs_within}),
        "closest_10": [{"hamming": h, "cst_test_frame": name(cst[c]), "a410_train_image": name(train[t])} for h, c, t in best],
        "seconds": round(time.time() - t0, 1),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=["split", "presence", "overlap"])
    ap.add_argument("--out", type=Path, default=Path("results/paper-checks"))
    ap.add_argument("--work", type=Path, default=D / "runs/paper_checks", help="where result files go")
    a = ap.parse_args(argv)
    rep = {"split": cmd_split, "presence": cmd_presence, "overlap": cmd_overlap}[a.check](a)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.check}.json"
    path.write_text(json.dumps(rep, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

"""Convert tdt.detect caches (.npz) to the flat binary the C++ tracker reads (.tdc).

    python cpp/scripts/npz_to_tdc.py --root ~/datasets/AntiUAV410 --split val \
        --cache ~/datasets/thermal-drone-tracker/cache/a410_s10_ft/AntiUAV410/val --out /tmp/tdc/val

Format (little endian): b"TDC1", int32 n_frames, int32 n_dets, int64 offsets[n_frames+1],
float32 boxes[n_dets, 4], float32 scores[n_dets], float32 patches[n_dets, 16, 16],
float32 shifts[n_frames, 2], float32 template[16, 16], float64 init_box[4].
The init box comes from the label file (as tdt.run uses it), not from the cache's float32 copy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for the tdt package
from tdt.data import load_split
from tdt.detect import load_cache


def write_tdc(path: Path, cache: dict, init_box) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n, d = int(cache["n_frames"]), len(cache["scores"])
    tpl = cache.get("template")
    tpl = np.zeros((16, 16), np.float32) if tpl is None else np.asarray(tpl, np.float32)
    with open(path, "wb") as f:
        f.write(b"TDC1")
        f.write(np.array([n, d], "<i4").tobytes())
        for arr, dt in ((cache["offsets"], "<i8"), (cache["boxes"], "<f4"), (cache["scores"], "<f4"),
                        (cache["patches"], "<f4"), (cache["shifts"], "<f4"), (tpl, "<f4"),
                        (np.asarray(init_box, float), "<f8")):
            f.write(np.ascontiguousarray(arr, dtype=dt).tobytes())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="dataset folder holding <split>/")
    ap.add_argument("--split", required=True)
    ap.add_argument("--cache", type=Path, required=True, help="folder of .npz caches for that split")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    seqs = load_split(a.root / a.split)
    if a.limit:
        seqs = seqs[: a.limit]
    for seq in seqs:
        write_tdc(a.out / f"{seq.name}.tdc", load_cache(a.cache / f"{seq.name}.npz"), seq.init_box)
    print(f"{len(seqs)} caches -> {a.out}")


if __name__ == "__main__":
    main()

"""Fake thermal sequences plus oracle-detector caches, for the C++/Python parity check in CI.

    python cpp/scripts/make_synth_caches.py --out /tmp/synth
    -> /tmp/synth/AntiUAV410/val/<seq>/...   and   /tmp/synth/cache/<seq>.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for the tdt package
from tdt.data import load_split  # noqa: E402
from tdt.detect import OracleDetector, detect_sequence, save_cache  # noqa: E402
from tdt.synth import make_dataset  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sequences", type=int, default=6)
    ap.add_argument("--frames", type=int, default=120)
    a = ap.parse_args(argv)
    root = make_dataset(a.out / "AntiUAV410", per_split={"val": a.sequences}, n=a.frames)
    det = OracleDetector(miss=0.15, clutter=1.5, seed=3)
    for s in load_split(root / "val"):
        save_cache(a.out / "cache" / f"{s.name}.npz", detect_sequence(det, s))
    print(f"{a.sequences} sequences -> {a.out}")


if __name__ == "__main__":
    main()

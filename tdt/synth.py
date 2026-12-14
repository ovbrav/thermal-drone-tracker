"""A tiny fake thermal-sky dataset in the real folder layout, for smoke tests and dry runs.

    python -m tdt.synth --out /tmp/fake_a410 --flavour antiuav410

Each sequence: a noisy grey sky, one warm drone a few pixels wide drifting across, a stretch where it
leaves view (exist = 0), and a warm "bird" that crosses the frame as a distractor. Small on purpose:
everything about it is fake except the file format.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tdt.data import BOX_KEYS


def make_sequence(seq_dir: Path, rng: np.random.Generator, n: int = 60, size=(160, 128),
                  gap=(25, 35), flavour: str = "antiuav410") -> None:
    W, H = size
    seq_dir.mkdir(parents=True, exist_ok=True)
    x, y = rng.uniform(20, 50), rng.uniform(30, H - 30)
    vx, vy = rng.uniform(0.8, 1.5), rng.uniform(-0.4, 0.4)
    bx, by, bvx = W - 10.0, rng.uniform(15, H - 15), -2.0
    sky = rng.normal(90, 4, (H, W))
    boxes, exist = [], []
    for i in range(n):
        img = sky + rng.normal(0, 3, (H, W))
        img[:, :] += np.linspace(-10, 10, W)[None, :]
        present = not (gap[0] <= i < gap[1])
        if present:
            img[int(y) - 2:int(y) + 2, int(x) - 3:int(x) + 3] += 70
            boxes.append([round(x - 3, 1), round(y - 2, 1), 6.0, 4.0])
            exist.append(1)
        else:
            boxes.append([])
            exist.append(0)
        if 0 < bx < W:
            img[int(by) - 1:int(by) + 2, int(bx) - 2:int(bx) + 2] += 50
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGB").save(seq_dir / f"{i + 1:06d}.jpg", quality=95)
        x, y, bx = x + vx, y + vy, bx + bvx
    (seq_dir / "IR_label.json").write_text(json.dumps({"exist": exist, BOX_KEYS[flavour]: boxes}))


def make_dataset(out: Path, flavour: str = "antiuav410", per_split=None, seed: int = 0, n: int = 60) -> Path:
    rng = np.random.default_rng(seed)
    per_split = per_split or {"train": 3, "val": 2, "test": 2}
    for split, k in per_split.items():
        att = out / "annos" / split / "att"
        att.mkdir(parents=True, exist_ok=True)
        for j in range(k):
            name = f"synth_{split}_{j:02d}"
            make_sequence(out / split / name, rng, n=n, flavour=flavour)
            # TC OV SV FM OC DBC TS SS MS NS: every fake drone is out of view for a stretch, tiny, with a bird
            (att / f"{name}.txt").write_text("0,1,0,0,0,1,1,0,0,0\n")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--flavour", default="antiuav410", choices=tuple(BOX_KEYS))
    a = ap.parse_args(argv)
    print(make_dataset(a.out, a.flavour))


if __name__ == "__main__":
    main()

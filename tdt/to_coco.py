"""Turn Anti-UAV410 sequences into an RF-DETR (COCO) detection set: one class, "drone".

    python -m tdt.to_coco --root ~/datasets/AntiUAV410 --out ~/datasets/thermal-drone-tracker/coco/a410_s10

Training uses the Anti-UAV410 train split only; validation uses the val split (for picking the
checkpoint and tuning the tracker). The test split is never converted: it is only ever run through the
full tracker, once, at the end.

Neighbouring frames are near copies, so we keep every Nth visible frame (default 10, about 20,000
images from the 200 training videos) plus every Mth frame where the drone is absent, as empty
"negative" images, so the detector learns that clouds, buildings and birds are not drones.
Images are symlinked, not copied (frames stay where the download put them).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from PIL import Image

from tdt.data import load_split

CLASSES = ["drone"]


def build_split(split_dir: Path, out: Path, stride: int, neg_stride: int, min_side: float = 1.0) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    coco = {"images": [], "annotations": [],
            "categories": [{"id": 0, "name": "drone", "supercategory": "none"}]}
    sizes: Counter = Counter()
    seqs = load_split(split_dir)
    for seq in seqs:
        wh = None
        for i, frame in enumerate(seq.frames):
            vis = seq.visible(i)
            if vis and i % stride:
                continue
            if not vis and (neg_stride <= 0 or i % neg_stride):
                continue
            if wh is None:
                with Image.open(frame) as im:
                    wh = im.size
            fname = f"{seq.name}__{frame.name}"
            link = out / fname
            if not link.exists():
                os.symlink(frame.resolve(), link)
            iid = len(coco["images"])
            coco["images"].append({"id": iid, "file_name": fname, "width": wh[0], "height": wh[1],
                                   "sequence": seq.name, "frame": i})
            if vis:
                x, y, w, h = seq.boxes[i]
                if min(w, h) < min_side:
                    continue
                coco["annotations"].append({"id": len(coco["annotations"]), "image_id": iid, "category_id": 0,
                                            "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
                side = (w * h) ** 0.5
                sizes["tiny (<8 px)" if side < 8 else "small (8-16)" if side < 16 else
                      "medium (16-32)" if side < 32 else "large (32+)"] += 1
    (out / "_annotations.coco.json").write_text(json.dumps(coco))
    return {"sequences": len(seqs), "images": len(coco["images"]), "boxes": len(coco["annotations"]),
            "empty_images": len(coco["images"]) - len({a["image_id"] for a in coco["annotations"]}),
            "box_sizes": dict(sizes)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="folder holding train/ val/ test/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=10, help="keep every Nth frame with a visible drone")
    ap.add_argument("--neg-stride", type=int, default=20, help="keep every Mth drone-absent frame (0 = none)")
    a = ap.parse_args(argv)
    stats = {"classes": CLASSES, "stride": a.stride, "neg_stride": a.neg_stride}
    for src, dst in (("train", "train"), ("val", "valid")):
        stats[dst] = build_split(a.root / src, a.out / dst, a.stride, a.neg_stride)
        print(dst, json.dumps(stats[dst]))
    # RF-DETR wants a test/ folder; point it at valid so nothing from the real test split leaks in.
    test = a.out / "test"
    if not test.exists():
        os.symlink((a.out / "valid").resolve(), test)
    (a.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()

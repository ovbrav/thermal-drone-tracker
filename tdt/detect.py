"""Run the detector over every frame of a split once and cache what the tracker needs.

    python -m tdt.detect --root ~/datasets/AntiUAV410 --split val  --weights MODEL.pth --name a410_s10
    python -m tdt.detect --root ~/datasets/AntiUAV410 --split test --weights MODEL.pth --name a410_s10
    python -m tdt.detect --root ... --split val --detector oracle --name oracle   # no model: noisy truth

Per sequence it writes one .npz: every detection above a low floor (default 0.05, top 20 per frame),
an appearance patch per detection, the camera shift between frames, and the frame-1 template. The
tracker and the tuner read only these files, so trying a new tracker setting takes seconds per
sequence on a CPU instead of re-running the network.

The "oracle" detector returns the true box with jitter plus random clutter boxes. It needs no model,
which makes it the smoke test, and it also measures how good the tracker could be with a perfect-ish
detector (an upper bound for the failure analysis: tracker errors vs detector errors).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from tdt.data import Sequence, load_split
from tdt.tracker import camera_shift, det_patches, init_patch

ROOT = Path.home() / "datasets/thermal-drone-tracker"


# ---- detectors ----------------------------------------------------------------------------------
class RFDETRDetector:
    """RF-DETR (Apache-2.0 sizes only), optionally with overlapping tiles for tiny targets."""

    def __init__(self, weights: Path, size: str = "large", resolution: int = 896, tile: int | None = None,
                 floor: float = 0.05, device: str | None = None):
        import rfdetr

        kw = dict(pretrain_weights=str(weights), resolution=resolution, num_classes=1)
        if device:
            kw["device"] = device
        self.model = getattr(rfdetr, f"RFDETR{size.capitalize()}")(**kw)
        self.tile, self.floor = tile, floor

    def __call__(self, rgb: np.ndarray, seq: Sequence | None = None, i: int | None = None):
        import torch
        from PIL import Image
        from torchvision.ops import nms

        img = Image.fromarray(rgb)
        crops, offs = [img], [(0, 0)]
        if self.tile and (img.width > self.tile or img.height > self.tile):
            for x0, y0, x1, y1 in tiles(img.width, img.height, self.tile):
                crops.append(img.crop((x0, y0, x1, y1)))
                offs.append((x0, y0))
        dets = self.model.predict(crops, threshold=self.floor)
        dets = dets if isinstance(dets, list) else [dets]
        B, S = [], []
        for d, (ox, oy) in zip(dets, offs):
            if len(d):
                b = d.xyxy.copy()
                b[:, [0, 2]] += ox
                b[:, [1, 3]] += oy
                B.append(b), S.append(d.confidence)
        if not B:
            return np.zeros((0, 4)), np.zeros(0)
        B, S = np.concatenate(B), np.concatenate(S)
        if len(crops) > 1:
            keep = nms(torch.tensor(B, dtype=torch.float32), torch.tensor(S, dtype=torch.float32), 0.5).numpy()
            B, S = B[keep], S[keep]
        return B, S


def tiles(w: int, h: int, t: int, overlap: float = 0.25):
    step = max(1, int(t * (1 - overlap)))
    xs = list(range(0, max(1, w - t) + 1, step)) or [0]
    ys = list(range(0, max(1, h - t) + 1, step)) or [0]
    if xs[-1] + t < w:
        xs.append(w - t)
    if ys[-1] + t < h:
        ys.append(h - t)
    return [(max(0, x), max(0, y), min(w, x + t), min(h, y + t)) for y in ys for x in xs]


class OracleDetector:
    """Truth plus noise: a miss rate, box jitter and clutter boxes. Not a result, a yardstick."""

    def __init__(self, miss: float = 0.1, jitter: float = 0.1, clutter: float = 1.0, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.miss, self.jitter, self.clutter = miss, jitter, clutter

    def __call__(self, rgb: np.ndarray, seq: Sequence, i: int):
        H, W = rgb.shape[:2]
        B, S = [], []
        if seq.visible(i) and self.rng.random() > self.miss:
            x, y, w, h = seq.boxes[i]
            j = self.rng.normal(0, self.jitter, 4) * [w, h, w, h]
            B.append([x + j[0], y + j[1], x + w + j[2], y + h + j[3]])
            S.append(self.rng.uniform(0.4, 0.95))
        for _ in range(self.rng.poisson(self.clutter)):
            s = self.rng.uniform(3, 20)
            x, y = self.rng.uniform(0, W - s), self.rng.uniform(0, H - s)
            B.append([x, y, x + s, y + s])
            S.append(self.rng.uniform(0.05, 0.6))
        return np.array(B, float).reshape(-1, 4), np.array(S, float)


# ---- cache --------------------------------------------------------------------------------------
def detect_sequence(det, seq: Sequence, top_k: int = 20) -> dict:
    import cv2

    offsets, boxes, scores, patches, shifts = [0], [], [], [], []
    prev = template = None
    for i, f in enumerate(seq.frames):
        bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if i == 0:
            template = init_patch(gray, seq.init_box)
        b, s = det(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), seq, i)
        order = np.argsort(-s)[:top_k]
        b, s = b[order], s[order]
        boxes.append(b.astype(np.float32))
        scores.append(s.astype(np.float32))
        patches.append(det_patches(gray, b))
        shifts.append(camera_shift(prev, gray))
        prev = gray
        offsets.append(offsets[-1] + len(b))
    return {
        "n_frames": len(seq), "offsets": np.array(offsets, np.int64),
        "boxes": np.concatenate(boxes) if boxes else np.zeros((0, 4), np.float32),
        "scores": np.concatenate(scores) if scores else np.zeros(0, np.float32),
        "patches": np.concatenate(patches) if patches else np.zeros((0, 16, 16), np.float16),
        "shifts": np.array(shifts, np.float32), "template": template,
        "init_box": np.array(seq.init_box, np.float32),
    }


def save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **cache)
    tmp.replace(path)


def load_cache(path: Path) -> dict:
    z = np.load(path)
    c = {k: z[k] for k in z.files}
    c["n_frames"] = int(c["n_frames"])
    return c


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="dataset folder holding train/ val/ test/")
    ap.add_argument("--split", required=True)
    ap.add_argument("--name", required=True, help="cache name, e.g. the model run name")
    ap.add_argument("--detector", default="rfdetr", choices=("rfdetr", "oracle"))
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--size", default="large")
    ap.add_argument("--resolution", type=int, default=896)
    ap.add_argument("--tile", type=int, default=0)
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0, help="only the first N sequences (smoke runs)")
    ap.add_argument("--out", type=Path, default=ROOT / "cache")
    a = ap.parse_args(argv)
    if a.detector == "rfdetr":
        if not a.weights:
            ap.error("--weights is required for the rfdetr detector")
        det = RFDETRDetector(a.weights, a.size, a.resolution, a.tile or None, a.floor, a.device)
    else:
        det = OracleDetector()
    seqs = load_split(a.root / a.split)
    if a.limit:
        seqs = seqs[: a.limit]
    dataset = a.root.name
    for k, seq in enumerate(seqs, 1):
        out = a.out / a.name / dataset / a.split / f"{seq.name}.npz"
        if out.exists():
            continue
        t0 = time.time()
        save_cache(out, detect_sequence(det, seq, a.top_k))
        print(f"[{k}/{len(seqs)}] {seq.name}: {len(seq)} frames, {len(seq) / (time.time() - t0):.1f} fps", flush=True)


if __name__ == "__main__":
    main()

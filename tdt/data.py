"""Read Anti-UAV410 and CST Anti-UAV sequences into one shape.

Both datasets use the same folder layout, but name the box key differently:

    <root>/<split>/<sequence>/000001.jpg ...  plus  IR_label.json
    Anti-UAV410: {"exist": [1, 1, 0, ...], "gt_rect": [[x, y, w, h], [], ...]}
    CST Anti-UAV: {"exist": [...],        "gt":      [[x, y, w, h], ...]}

Boxes are (left, top, width, height) in pixels. A frame where the drone is out of view or hidden has
exist = 0 and usually an empty box. Per-sequence attribute flags live in the Anti-UAV410 toolkit repo
(annos/<split>/att/<sequence>.txt, ten 0/1 flags in ATTRIBUTES order), not in the dataset download.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Order used by the Anti-UAV410 toolkit's attribute files.
ATTRIBUTES = ("TC", "OV", "SV", "FM", "OC", "DBC", "TS", "SS", "MS", "NS")
ATTRIBUTE_NAMES = {
    "TC": "Thermal crossover", "OV": "Out of view", "SV": "Scale variation", "FM": "Fast motion",
    "OC": "Occlusion", "DBC": "Dynamic background clutter", "TS": "Tiny size", "SS": "Small size",
    "MS": "Medium size", "NS": "Normal size",
}
BOX_KEYS = {"antiuav410": "gt_rect", "cst": "gt"}


@dataclass
class Sequence:
    name: str
    frames: list[Path]
    boxes: list[list[float]]          # one per frame; [] when there is no box
    exist: list[int]                  # one per frame
    attributes: dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def init_box(self) -> list[float]:
        """The box the benchmark hands the tracker on frame 1 (one-pass evaluation)."""
        return self.boxes[0]

    def visible(self, i: int) -> bool:
        b = self.boxes[i]
        return bool(self.exist[i]) and len(b) == 4 and sum(b) > 0


def detect_flavour(label: dict) -> str:
    if "gt_rect" in label:
        return "antiuav410"
    if "gt" in label:
        return "cst"
    raise ValueError(f"unknown label keys: {sorted(label)}")


def load_sequence(seq_dir: Path, att_dir: Path | None = None) -> Sequence:
    seq_dir = Path(seq_dir)
    label = json.loads((seq_dir / "IR_label.json").read_text())
    boxes = label[BOX_KEYS[detect_flavour(label)]]
    frames = sorted(seq_dir.glob("*.jpg"))
    if len(frames) != len(boxes):
        raise ValueError(f"{seq_dir.name}: {len(frames)} frames but {len(boxes)} boxes")
    exist = [int(e) for e in label.get("exist", [1 if len(b) == 4 else 0 for b in boxes])]
    boxes = [list(map(float, b)) if len(b) == 4 else [] for b in boxes]
    atts = {}
    if att_dir is not None and (Path(att_dir) / f"{seq_dir.name}.txt").exists():
        flags = (Path(att_dir) / f"{seq_dir.name}.txt").read_text().replace(",", " ").split()
        atts = {k: int(float(v)) for k, v in zip(ATTRIBUTES, flags)}
    return Sequence(seq_dir.name, frames, boxes, exist, atts)


def list_sequences(split_dir: Path) -> list[Path]:
    return sorted(p.parent for p in Path(split_dir).glob("*/IR_label.json"))


def load_split(split_dir: Path, att_dir: Path | None = None) -> list[Sequence]:
    return [load_sequence(d, att_dir) for d in list_sequences(split_dir)]


def xywh_to_xyxy(b) -> np.ndarray:
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    return np.c_[b[:, :2], b[:, :2] + b[:, 2:]]


def xyxy_to_xywh(b) -> np.ndarray:
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    return np.c_[b[:, :2], b[:, 2:] - b[:, :2]]

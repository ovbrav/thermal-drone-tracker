"""Single-drone tracking by detection, with a presence ("is it still there?") score.

The benchmark hands the tracker the drone's box on frame 1, then scores every later frame: box overlap
when the drone is visible, and credit for saying "absent" (no box) when it is not. So the tracker has
two jobs per frame: pick which detection (if any) is our drone, and decide whether to report a box.

Per frame:
  1. Predict where the drone should be: last position plus velocity, corrected for camera pan
     (phase correlation between frames, the same trick as aerial-awareness).
  2. Score every detection as a candidate:
        candidate = detector score ** score_power * (w_motion * motion + w_app * appearance + w_size * size)
     motion: Gaussian on distance from the prediction; the search radius grows each frame we miss,
             and after `reacquire_after` misses we search the whole frame (re-detection).
     appearance: normalised cross-correlation of the thermal patch against a template from frame 1,
             slowly refreshed on confident hits.
     size: penalises a jump in box area.
  3. Accept the best candidate if it clears `accept`; update position, velocity, size and template.
  4. Presence score = exponential average of the accepted candidate score (0 when nothing is accepted).
     Report a box only while presence >= `present`; for up to `coast` missed frames, report the
     predicted box (short dropouts are usually detector misses, not the drone leaving).

Every threshold lives in TrackerConfig and is tuned on the val split only (tdt.tune), against cached
detections, so tuning takes minutes on a CPU.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

PATCH = 16


@dataclass
class TrackerConfig:
    accept: float = 0.25          # minimum candidate score to accept a detection as the drone
    present: float = 0.30         # presence score needed to report a box
    presence_decay: float = 0.6   # EMA weight on the previous presence score
    coast: int = 3                # missed frames during which the predicted box is still reported
    reacquire_after: int = 10     # missed frames after which the whole frame is searched
    radius: float = 4.0           # base search radius, in drone sizes
    radius_floor: float = 20.0    # ... but never less than this many pixels
    radius_growth: float = 0.3    # radius grows by this fraction per missed frame
    w_motion: float = 0.5
    w_app: float = 0.35
    w_size: float = 0.15
    score_power: float = 1.0
    velocity_gain: float = 0.5    # alpha-beta filter gain on velocity
    template_lr: float = 0.1      # how fast the appearance template adapts on confident hits
    template_min: float = 0.6     # only refresh the template on hits above this candidate score
    camera_motion: bool = True

    def as_dict(self) -> dict:
        return asdict(self)


def _patch(gray: np.ndarray, cx: float, cy: float, w: float, h: float) -> np.ndarray | None:
    import cv2

    side = max(9.0, 3.0 * max(w, h))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    H, W = gray.shape[:2]
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
        return None
    crop = gray[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    if crop.size == 0:
        return None
    p = cv2.resize(crop.astype(np.float32), (PATCH, PATCH), interpolation=cv2.INTER_AREA)
    p -= p.mean()
    n = np.linalg.norm(p)
    return p / n if n > 1e-6 else None


def _ncc(a, b) -> float:
    if a is None or b is None:
        return 0.5  # unknown appearance: neutral
    return float(np.clip((np.sum(a * b) + 1) / 2, 0, 1))


def camera_shift(prev: np.ndarray | None, cur: np.ndarray, scale: float = 0.5) -> tuple[float, float]:
    """Global (dx, dy) image shift from prev to cur, in full-resolution pixels."""
    import cv2

    if prev is None or prev.shape != cur.shape:
        return 0.0, 0.0
    a = cv2.resize(prev, None, fx=scale, fy=scale).astype(np.float32)
    b = cv2.resize(cur, None, fx=scale, fy=scale).astype(np.float32)
    (dx, dy), response = cv2.phaseCorrelate(a, b)
    return (dx / scale, dy / scale) if response > 0.05 else (0.0, 0.0)


def det_patches(gray: np.ndarray, dets_xyxy) -> np.ndarray:
    """Appearance patches for each detection, (N, PATCH, PATCH) float16; zeros where none could be cut.
    tdt.detect stores these next to the detections, so tracking and tuning never reopen the images."""
    d = np.asarray(dets_xyxy, float).reshape(-1, 4)
    out = np.zeros((len(d), PATCH, PATCH), np.float16)
    for k, (x0, y0, x1, y1) in enumerate(d):
        p = _patch(gray, (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, 1), max(y1 - y0, 1))
        if p is not None:
            out[k] = p
    return out


def init_patch(gray: np.ndarray, box_xywh) -> np.ndarray:
    x, y, w, h = map(float, box_xywh)
    p = _patch(gray, x + w / 2, y + h / 2, max(w, 1), max(h, 1))
    return np.zeros((PATCH, PATCH), np.float16) if p is None else p.astype(np.float16)


def _valid(p) -> np.ndarray | None:
    if p is None:
        return None
    p = np.asarray(p, np.float32)
    return p if np.any(p) else None


class SingleDroneTracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()

    # ---- state -------------------------------------------------------------------------------
    def init(self, box_xywh, template=None) -> list[float]:
        """template: init_patch(first_frame, box_xywh), or None to track without appearance."""
        x, y, w, h = map(float, box_xywh)
        self.cx, self.cy, self.w, self.h = x + w / 2, y + h / 2, max(w, 1.0), max(h, 1.0)
        self.vx = self.vy = 0.0
        self.missed = 0
        self.presence = 1.0
        self.template = _valid(template)
        self.last_candidate = 1.0
        return [x, y, w, h]

    def _box(self) -> list[float]:
        return [self.cx - self.w / 2, self.cy - self.h / 2, self.w, self.h]

    # ---- one frame ---------------------------------------------------------------------------
    def candidate_scores(self, d: np.ndarray, scores: np.ndarray, patches, px: float, py: float) -> np.ndarray:
        c = self.cfg
        if len(d) == 0:
            return np.zeros(0)
        cx, cy = (d[:, 0] + d[:, 2]) / 2, (d[:, 1] + d[:, 3]) / 2
        w, h = np.maximum(d[:, 2] - d[:, 0], 1), np.maximum(d[:, 3] - d[:, 1], 1)
        if self.missed >= c.reacquire_after:
            motion = np.ones(len(d))
        else:
            size = math.sqrt(self.w * self.h)
            r = max(c.radius * size, c.radius_floor) * (1 + c.radius_growth * self.missed)
            motion = np.exp(-((cx - px) ** 2 + (cy - py) ** 2) / (2 * r * r))
        size_term = np.exp(-np.abs(np.log((w * h) / (self.w * self.h))))
        if patches is not None and self.template is not None:
            app = np.array([_ncc(self.template, _valid(p)) for p in patches])
        else:
            app = np.full(len(d), 0.5)
        mix = c.w_motion * motion + c.w_app * app + c.w_size * size_term
        return np.power(np.clip(scores, 0, 1), c.score_power) * mix

    def update(self, dets_xyxy, scores, patches=None, shift=(0.0, 0.0)) -> tuple[list[float], float]:
        """dets_xyxy (N,4), scores (N,), patches (N,16,16) from det_patches or None, shift = camera
        (dx, dy) since the last frame. -> (box as [x, y, w, h], or [] for "absent"; presence score)."""
        c = self.cfg
        dx, dy = shift if c.camera_motion else (0.0, 0.0)
        d = np.asarray(dets_xyxy, float).reshape(-1, 4)
        px, py = self.cx + self.vx + dx, self.cy + self.vy + dy
        cand = self.candidate_scores(d, np.asarray(scores, float).reshape(-1), patches, px, py)
        best = int(np.argmax(cand)) if len(cand) else -1
        hit = best >= 0 and cand[best] >= c.accept
        if hit:
            x0, y0, x1, y1 = d[best]
            ncx, ncy = (x0 + x1) / 2, (y0 + y1) / 2
            if self.missed == 0:
                g = c.velocity_gain
                self.vx = (1 - g) * self.vx + g * (ncx - self.cx - dx)
                self.vy = (1 - g) * self.vy + g * (ncy - self.cy - dy)
            else:
                self.vx = self.vy = 0.0  # re-acquired after a gap: old velocity is stale
            self.cx, self.cy, self.w, self.h = ncx, ncy, max(x1 - x0, 1.0), max(y1 - y0, 1.0)
            self.missed = 0
            p = _valid(patches[best]) if patches is not None else None
            if p is not None and self.template is not None and cand[best] >= c.template_min:
                t = (1 - c.template_lr) * self.template + c.template_lr * p
                self.template = t / max(np.linalg.norm(t), 1e-6)
        else:
            self.cx, self.cy = px, py
            self.missed += 1
        self.last_candidate = float(cand[best]) if hit else 0.0
        self.presence = c.presence_decay * self.presence + (1 - c.presence_decay) * self.last_candidate
        report = self.presence >= c.present and (hit or self.missed <= c.coast)
        return (self._box() if report else []), float(self.presence)


def track_cached(init_box, cache: dict, cfg: TrackerConfig | None = None, missed: list | None = None):
    """Run on one sequence's cached detections (see tdt.detect.load_cache). Frame 1 reports the given
    box, as the toolkits expect. -> (boxes, presence). If a list is passed as `missed`, it is filled with
    the per-frame count of frames since the last accepted detection (0 = locked, >0 = coasting)."""
    trk = SingleDroneTracker(cfg)
    out, pres = [trk.init(init_box, cache.get("template"))], [1.0]
    if missed is not None:
        missed.append(0)
    for i in range(1, cache["n_frames"]):
        a, b = cache["offsets"][i], cache["offsets"][i + 1]
        patches = cache["patches"][a:b] if "patches" in cache else None
        box, p = trk.update(cache["boxes"][a:b], cache["scores"][a:b], patches, tuple(cache["shifts"][i]))
        out.append(box)
        pres.append(p)
        if missed is not None:
            missed.append(trk.missed)
    return out, pres

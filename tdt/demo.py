"""The demo video: a tiny drone boxed, lost, flagged ABSENT, then re-acquired; optionally a failure reel.

    python -m tdt.demo --root ~/datasets/AntiUAV410 --split test --cache a410_s10 \
        --config configs/tracker_tuned.json --out docs/demo.mp4                 # picks the clip itself
    python -m tdt.demo ... --sequence <name> --start 300 --seconds 15          # a chosen clip
    python -m tdt.demo ... --failures 3 --out docs/failures.mp4                 # worst sequences, 3 s each

The tracker is re-run from the cached detections, so the video shows exactly what was scored. Each frame
shows: the truth box (thin white, optional), our box (green while locked, amber while coasting on a
prediction), an ABSENT banner when we report no box, a presence-score bar, and a red "RE-ACQUIRED"
flash on the first frame we lock on again after an absent stretch. Frames are upscaled for viewing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tdt.data import Sequence, load_split
from tdt.detect import ROOT, load_cache
from tdt.metrics import frame_scores
from tdt.run import load_config
from tdt.tracker import track_cached

GREEN, AMBER, RED, WHITE, GREY = (80, 220, 80), (0, 190, 255), (60, 60, 255), (255, 255, 255), (150, 150, 150)


def pick_clip(seq: Sequence, boxes: list, fps: int, seconds: float) -> int | None:
    """Start frame of a window that holds: locked, then an absent stretch we reported, then a re-lock."""
    n = int(fps * seconds)
    for i in range(1, len(seq) - 1):
        if boxes[i - 1] and not boxes[i] and not seq.exist[i]:          # we went absent, truly absent
            j = next((k for k in range(i, len(seq)) if boxes[k]), None)
            if j is None or j - i > n * 0.6:
                continue
            if seq.visible(j):                                          # and re-locked on the drone
                start = max(0, i - int(n * 0.35))
                return min(start, max(0, len(seq) - n))
    return None


def choose(seqs, results, fps, seconds):
    """Best demo candidate: a clip exists and the sequence scored well (it should look like it works)."""
    cands = []
    for s in seqs:
        st = pick_clip(s, results[s.name][0], fps, seconds)
        if st is not None:
            sc = [x[2] for x in frame_scores(results[s.name][0][st:st + int(fps * seconds)], _slice(s, st, int(fps * seconds)))]
            cands.append((float(np.mean(sc)) if sc else 0, s, st))
    return max(cands, key=lambda c: c[0]) if cands else None


def _slice(s: Sequence, a: int, n: int) -> Sequence:
    return Sequence(s.name, s.frames[a:a + n], s.boxes[a:a + n], s.exist[a:a + n], s.attributes)


def render(seq: Sequence, boxes, presence, start: int, n: int, scale: int = 2, show_truth: bool = True,
           title: str = "", threshold: float | None = None, missed: list | None = None, ui: float = 1.0):
    """ui scales every overlay (lines, text, banners) so a high-resolution render keeps the same layout."""
    import cv2

    def u(v):
        return round(v * ui)

    def t(v):
        return v * ui

    frames, was_absent = [], False
    for i in range(start, min(start + n, len(seq))):
        img = cv2.imread(str(seq.frames[i]), cv2.IMREAD_COLOR)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        H, W = img.shape[:2]
        if show_truth and seq.visible(i):
            x, y, w, h = (np.array(seq.boxes[i]) * scale).astype(int)
            cv2.rectangle(img, (x - u(3), y - u(3)), (x + w + u(3), y + h + u(3)), GREY, max(1, u(1)), cv2.LINE_AA)
        b = boxes[i]
        if b:
            coasting = bool(missed and missed[i] > 0)
            x, y, w, h = (np.array(b) * scale).astype(int)
            col = AMBER if coasting else GREEN
            cv2.rectangle(img, (x, y), (x + w, y + h), col, max(1, u(2)), cv2.LINE_AA)
            cv2.putText(img, "DRONE", (x, max(u(14), y - u(6))), cv2.FONT_HERSHEY_SIMPLEX, t(0.5), col, max(1, u(1)), cv2.LINE_AA)
            if was_absent:
                cv2.rectangle(img, (0, 0), (W - 1, H - 1), RED, u(6))
                cv2.putText(img, "RE-ACQUIRED", (W // 2 - u(90), u(62)), cv2.FONT_HERSHEY_SIMPLEX, t(0.9), RED, u(2), cv2.LINE_AA)
            was_absent = False
        else:
            cv2.rectangle(img, (W // 2 - u(80), u(34)), (W // 2 + u(80), u(70)), (40, 40, 40), -1)
            cv2.putText(img, "ABSENT", (W // 2 - u(55), u(62)), cv2.FONT_HERSHEY_SIMPLEX, t(0.9), AMBER, u(2), cv2.LINE_AA)
            was_absent = True
        # presence bar
        bw = int(u(160) * min(1.0, presence[i]))
        cv2.rectangle(img, (u(12), H - u(28)), (u(172), H - u(12)), (40, 40, 40), -1)
        cv2.rectangle(img, (u(12), H - u(28)), (u(12) + bw, H - u(12)), GREEN if b else AMBER, -1)
        if threshold is not None:
            tx = u(12) + int(u(160) * threshold)
            cv2.line(img, (tx, H - u(32)), (tx, H - u(8)), WHITE, max(1, u(1)))
        cv2.putText(img, f"presence {presence[i]:.2f}", (u(180), H - u(14)), cv2.FONT_HERSHEY_SIMPLEX, t(0.45), WHITE,
                    max(1, u(1)), cv2.LINE_AA)
        if title:
            cv2.putText(img, title, (u(12), u(22)), cv2.FONT_HERSHEY_SIMPLEX, t(0.5), WHITE, max(1, u(1)), cv2.LINE_AA)
        frames.append(img)
    return frames


def write_video(frames, path: Path, fps: int) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    H, W = frames[0].shape[:2]
    # H.264 ("avc1") plays in browsers and on GitHub; OpenCV's bundled FFmpeg writes it directly on most
    # builds. Fall back to MPEG-4 Part 2 ("mp4v") plus an ffmpeg re-encode where it can't.
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H))
    h264 = vw.isOpened()
    if not h264:
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in frames:
        vw.write(f if f.shape[:2] == (H, W) else cv2.resize(f, (W, H)))
    vw.release()
    import shutil
    import subprocess

    if not h264 and shutil.which("ffmpeg"):  # re-encode to H.264 so it plays in browsers and on GitHub
        tmp = path.with_name(path.stem + ".h264.mp4")
        ok = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264", "-pix_fmt",
                             "yuv420p", "-crf", "20", "-movflags", "+faststart", str(tmp)]).returncode == 0
        if ok:
            tmp.replace(path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--sequence", default=None)
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--failures", type=int, default=0, help="instead: the N lowest-SA sequences, 3 s each")
    ap.add_argument("--no-truth", action="store_true")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--ui-scale", type=float, default=1.0, help="overlay size; set to --scale for an HD render")
    ap.add_argument("--cache-root", type=Path, default=ROOT / "cache")
    ap.add_argument("--out", type=Path, default=Path("docs/demo.mp4"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    seqs = load_split(a.root / a.split)
    if a.sequence:
        seqs = [s for s in seqs if s.name == a.sequence]
        if not seqs:
            ap.error(f"no sequence {a.sequence}")
    cdir = a.cache_root / a.cache / a.root.name / a.split
    results, misses = {}, {}
    for s in seqs:
        misses[s.name] = []
        results[s.name] = track_cached(s.init_box, load_cache(cdir / f"{s.name}.npz"), cfg, misses[s.name])
    n = int(a.fps * a.seconds)
    if a.failures:
        from tdt.metrics import state_accuracy

        worst = sorted(seqs, key=lambda s: state_accuracy(results[s.name][0], s))[: a.failures]
        frames = []
        for s in worst:
            boxes, pres = results[s.name]
            bad = next((x[0] for x in frame_scores(boxes, s) if x[2] < 0.3 and x[0] > 0), 1)
            st = max(0, bad - a.fps)
            sa = state_accuracy(boxes, s)
            frames += render(s, boxes, pres, st, a.fps * 3, a.scale, not a.no_truth,
                             f"FAILURE  {s.name}  SA {100 * sa:.0f}", cfg.present, misses[s.name])
    else:
        if a.sequence and a.start is not None:
            s, st = seqs[0], a.start
        else:
            pick = choose(seqs, results, a.fps, a.seconds)
            if pick is None:
                raise SystemExit("no clip with a lost-absent-reacquired pattern; pass --sequence and --start")
            _, s, st = pick
        boxes, pres = results[s.name]
        frames = render(s, boxes, pres, st, n, a.scale, not a.no_truth, f"{a.root.name} {a.split}  {s.name}", cfg.present,
                        misses[s.name], a.ui_scale)
        print(f"clip: {s.name} frames {st}-{st + len(frames)}")
    write_video(frames, a.out, a.fps)
    print(f"wrote {a.out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()

# Thermal counter-drone tracker

Find a drone a few pixels wide in thermal video, hold the track through clutter, say "absent" when it
leaves view, and pick it up again when it comes back. Scored with mean state accuracy (mSA) on the
Anti-UAV410 test set, where the published SiamDT tracker scores **67.69 mSA**.

> Status (2026-12-14): code skeleton with smoke tests on fake data. No real-data results yet: the
> detector trains on the Mac Studio once the current aerial-awareness job finishes.

## How it works

Tracking by detection, in three parts:

1. **Detector**: RF-DETR Large (Apache-2.0), fine-tuned as a one-class "drone" detector on every
   10th frame of the 200 Anti-UAV410 training videos, plus drone-free frames as negatives
   (`tdt/to_coco.py`, `tdt/train.py`).
2. **Tracker**: given the drone's box on frame 1 (the benchmark's one-pass protocol), it scores each
   detection by detector confidence, distance from the predicted position (with camera-pan
   correction), thermal appearance against a template, and size change (`tdt/tracker.py`).
3. **Presence score**: a running average of how well the chosen detection matched. Below a threshold
   the tracker reports "absent" (no box), which mSA rewards when the drone really is gone. After a long
   gap the search widens to the whole frame to re-acquire.

Detections are cached once per split (`tdt/detect.py`); the tracker and its threshold search
(`tdt/tune.py`, val split only) run on the cache in minutes on a CPU.

## Evaluation rules (fixed before any real result)

* Train on Anti-UAV410 **train**, pick the checkpoint and tune the tracker on **val**, run **test once**
  with the frozen settings in `configs/tracker_tuned.json`.
* `tdt/metrics.py` re-implements the toolkit's SA exactly (checked against the official `eval()` on
  500 random sequences: max difference 3e-16), and `scripts/verify_official.sh` re-scores our result
  files with the untouched official code. Published numbers come from the official code.
* Reported alongside mSA: per-attribute mSA (tiny size, thermal crossover, out of view, fast motion,
  occlusion, background clutter, ...), where the points were lost (missed, false alarm, wrong object,
  loose box), false alarms per 1,000 drone-absent frames for the raw detector and the tracker, and the
  same on the background-clutter videos (birds, clouds, buildings).
* Zero-shot on **CST Anti-UAV** test (no CST training), best published there: 35.92 mSA (GlobalTrack,
  trained on CST).
* An "oracle" run (true boxes plus noise and clutter) separates tracker errors from detector errors.
* Wording: "level with" the published number unless the result clearly beats it.

## Run it

```bash
python -m pytest -q tests                                # smoke tests, fake data, no GPU
zsh scripts/download.sh                                  # datasets + official toolkits (Mac)
nohup zsh scripts/mac_queue.sh &                         # convert, train, detect, tune, test once
```

## Data and licences

See [DATASETS.md](DATASETS.md). Both datasets are for academic, non-commercial research; this repo
holds code and our results only, never the data. Code: MIT.

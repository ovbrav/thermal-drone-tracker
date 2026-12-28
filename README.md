# Thermal counter-drone tracker

Find a drone a few pixels wide in thermal video, hold the track through clutter, say "absent" when it
leaves view, and pick it up again when it comes back. Scored with mean state accuracy (mSA) on the
Anti-UAV410 and CST Anti-UAV test sets, against published trackers re-scored with the official code.

I set the goals and direct the work; AI coding agents write most of the code.

<p align="center"><img src="docs/demo.gif" width="360" alt="Thermal test video: a tiny drone is boxed, the tracker reports ABSENT when it leaves view, then re-acquires it"></p>
<p align="center"><sub>Anti-UAV410 test video the model never trained on: lock, "absent" while the drone is out of view, re-acquire. Full video: <a href="docs/demo.mp4">docs/demo.mp4</a></sub></p>

## Results (2026-12-28)

| Test set | Ours, mean of three training seeds | Published baseline, re-scored by us with the official code |
|---|---|---|
| **Anti-UAV410 test** (120 videos) | **70.74 mSA** (70.28 to 71.02) | SiamDT 68.19 (67.69 as retrained by the CST Anti-UAV authors) |
| **CST Anti-UAV test** (60 videos), trained only on Anti-UAV410 | **43.41 mSA** (42.88 to 44.28) | GlobalTrack 35.92, SiamDT 35.84 trained on CST; about 31 when trained on Anti-UAV410 only, as we were. A larger SAM 3 model trained only on Anti-UAV410 reports 58.42 |

**Read these with the numbers:**

* **Three training seeds, and the released model is the best of them on Anti-UAV410.** It scores 71.02 / 43.07
  (Anti-UAV410 / CST). Two repeats of the same recipe score 70.28 / 42.88 and 70.93 / 44.28. For each, the model and
  tracker settings were picked on val, and each test set was run once. All three beat SiamDT video by video:
  +2.83, +2.08 and +2.74, every 95% interval above zero. Files: `results/seeds/seeds.json`,
  `scripts/seed_runs.sh`. **Everything below this point is about the released model.**
* **Uncertainty over videos.** Resampling the 120 test videos gives 71.02 a 95% interval of [68.4, 73.4]. That contains
  the best result we found in a paper (70.86, a fine-tuned SAM 3 model), so the two are level. ReSeT, a code
  release without a paper, scores higher: 73.82. The gap to SiamDT can be tested video by video: +2.83 [1.51, 4.21]. CST is 43.07 [39.5, 46.6].
* **Part of the score is for saying "absent".** The metric gives credit for drawing no box when the drone is gone,
  and SiamDT always draws one. If our tracker is forced to draw a box on every frame, Anti-UAV410 falls from 71.02
  to 70.17 and CST from 43.07 to 33.41. On CST, 33.41 is still above trackers trained on Anti-UAV410 only (31.0)
  but **below** the ones trained on CST (35.92, 35.84). So the lead over CST-trained trackers comes from knowing
  when the drone is gone, not from locating it better. On Anti-UAV410, about half of the 2.83 points is absent-frame
  credit, and the evidence that we also locate the drone better is weaker (+1.49 IoU on visible frames
  [0.37, 2.64], Wilcoxon p = 0.09). Files: `results/paper-checks/`, run after the main results were fixed.

All of our test numbers come from the official toolkits' own scoring code, run on our result files
(`scripts/verify_official.sh` for Anti-UAV410, the CST toolkit's sequence-level `eval()` for CST);
our own metric code agrees to the last digit. mSA here is the toolkits' state accuracy (SA), averaged
over sequences; papers usually just call it SA. Training data: the Anti-UAV410 train split only
(detector started from the public RF-DETR checkpoint: DINOv2 backbone, Objects365 and COCO), no other
drone data.

* **Anti-UAV410:** 2.83 points above SiamDT, the published tracker we re-scored (2.55 for the three-seed mean). SiamDT's released
  result files score 68.19 against the current test labels, the figure MCATrack's table also prints. The
  CST Anti-UAV authors retrained SiamDT and got 67.69; we compare against the higher 68.19. Our search
  (24 Dec 2026, not exhaustive) found this around our score:
  * **Higher: ReSeT, 73.82.** [ReSeT](https://github.com/JasherSU/ReSeT) (Dec 2026) is a public code release; we
    found no paper for it yet. We re-scored its released result files and get the same 73.82, which is 2.80 above
    ours [0.12, 5.32], better on 83 of 120 videos. It also locates visible drones better (75.11 vs 70.94 mean IoU).
    Files: `results/baselines/reset_test.json`, `scripts/rescore_reset.py`.
  * **Level: 70.86,** the best result we found in a paper: a fine-tuned SAM 3 with target masks
    ([Hu et al.](https://www.mdpi.com/2072-4292/18/23/4233), Remote Sensing, Dec 2026). Our three-seed mean is 0.12 below it
    and our released model 0.16 above: no real difference.
  * **Lower, as published:** 69.41 (SAM-STIR, IEEE TGRS 2026, read from its abstract only), 69.18 (MCATrack, ICCV 2025,
    Table 4), 69.1 (FSTC-DiMP), 69.06 (DAFTrack), 68.81 (DLST), 68.58 (Enhanced-SiamDT), 68.5 (CMRTrack), 68.44 (MTV, IEEE TCSVT 2026,
    Table I), 67.03 (SiamDiff) and
    66.3 (UAUTrack). We found no result files for these, so we could not re-score them.
  * **Not comparable:** SiamDFF (Fang et al., arXiv 2512.04581, listed as accepted by IEEE Transactions on Multimedia)
    reports 0.721 mSA on "UAV410" in its supplementary Table VIII. It cites the earlier Anti-UAV dataset paper for
    "UAV410", describes training on ten other infrared sequences, does not state the split or how mSA was
    computed, and its baselines score far below their standard-protocol numbers (GlobalTrack 60.1 there vs
    66.3-66.45 in the Anti-UAV410, UAUTrack and MCATrack papers; ROMTrack 30.9 vs 55.7).

  So we do not claim the top score. Until 24 Dec 2026 this page said "above every published result we found"; the two
  December results changed that.
* **CST Anti-UAV, trained only on Anti-UAV410:** our detector never saw a CST frame and the tracker
  settings were tuned on Anti-UAV410 val only. (We avoid "zero-shot": the model was trained on thermal
  drone tracking, just not on CST.) The CST paper's own runs of SiamDT and
  GlobalTrack trained on Anti-UAV410 only score 30.95 and 30.96 (its Table 4). A much larger model does far better
  in the same setting: SAM 3 fine-tuned on Anti-UAV410 only reports 58.42
  ([Hu et al.](https://www.mdpi.com/2072-4292/18/23/4233)). SAM-STIR, by the same authors, reports 62.63; we could read
  only its abstract, so we don't know its training data. ReSeT, trained on CST, reports 40.73 at best. SiamDT and
  GlobalTrack trained on CST score 35.84 and 35.92, and those reproduce exactly from the released result files
  (`results/baselines/cst_test.json`).

**Anti-UAV410 test by attribute** (number of videos in brackets; from `docs/results_a410.md`). We are
ahead of SiamDT on all 10 attributes; this comparison is against SiamDT only, not ReSeT
or the other newer trackers:

| | Ours | SiamDT | Gap |
|---|---|---|---|
| Overall (120) | **71.02** | 68.19 | +2.83 |
| Thermal crossover (81) | 67.91 | 63.98 | +3.93 |
| Out of view (31) | 66.30 | 59.06 | +7.24 |
| Scale variation (27) | 64.41 | 60.64 | +3.77 |
| Fast motion (52) | 67.88 | 64.21 | +3.67 |
| Occlusion (12) | 55.39 | 43.94 | +11.45 |
| Dynamic background clutter (21) | 60.74 | 53.51 | +7.23 |
| Tiny size (33) | 61.36 | 55.99 | +5.37 |
| Small size (87) | 68.06 | 64.03 | +4.03 |
| Medium size (84) | 73.15 | 70.65 | +2.50 |
| Normal size (32) | 75.39 | 72.97 | +2.42 |

![State accuracy by attribute](docs/results_a410.png)

**Where the remaining points are.** Out of 129,652 Anti-UAV410 test frames, the biggest losses are
6,624 frames where the drone was visible and we said absent, and 6,081 with the box on the wrong
object (mostly clutter); then 2,025 with a loose box. False alarms are a smaller loss in points:
when the drone is really gone we still draw a box on 313 of every 1,000 such frames (328 on CST;
the raw detector alone, at 0.5 confidence, would be 131 and 84). SiamDT never reports "absent" at
all (1,000 of 1,000). But drone-absent frames are only 2% of the test set (2,622 frames), so they
cap what fixing false alarms can add.

We tried that anyway (2026-12-16, val only): a minimum detector score for accepting a detection,
since boxes drawn on clutter while the drone is gone score much lower (median 0.39) than correct
locks (median 0.83). Tuned on val, it did not help (best 73.61 val mSA vs 73.65 for the frozen
settings): what it saved on drone-absent frames it lost on real detections with low scores. The
test set was not run again. The next gains are more likely in the detector (missed tiny drones,
clutter it mistakes for drones) than in the tracker's "absent" logic.

**Videos:** [`docs/demo.mp4`](docs/demo.mp4) (15 s, test video 3700000000002_153934_1: a drone about
10 pixels across is tracked, flies out of view, the tracker says ABSENT, then re-acquires it when it
comes back) and [`docs/failures.mp4`](docs/failures.mp4) (the three lowest-scoring test videos, 3 s
each: a tiny drone missed against hills, a box stuck on city clutter next to the drone, and a miss
under a camera's on-screen overlay).

**How these numbers were made:**

1. RF-DETR Large (public pretrained weights) trained on Anti-UAV410 train for 6 epochs (learning rate 1e-4), stopped
   when val accuracy levelled off (best val box mAP50-95 0.523), then fine-tuned for 5 epochs at a
   tenth of the learning rate from the best epoch. The queue kept whichever model scored higher on
   val: the fine-tuned one, 0.5235 vs 0.5229 (a tie in practice).
2. Tracker settings tuned on Anti-UAV410 **val** only (400 random trials: 73.65 val mSA, 73.40 with
   defaults), then frozen in `configs/tracker_tuned.json` and committed before the test set was run.
3. Test run **once** with those frozen settings, re-scored with the official toolkit.
4. CST: the same model and frozen settings, no CST tuning or training.

Summary files: `results/summary/a410_test_report.json`, `results/summary/cst_test_report.json`
(including CST's own 11 attributes), `results/baselines/siamdt_test.json` (64 published Anti-UAV410
trackers re-scored), `results/baselines/cst_test.json` (22 published CST trackers re-scored).

## C++ edge version

`cpp/` is a C++17 version of the full tracker that runs the detector through ONNX Runtime on the CPU, with no Python
at run time. On val it gives the same results as the Python pipeline. The tracker scores 73.65 mSA on all 90
sequences, the same as Python, and no frame differs. The full C++ pipeline from JPEG frames scores 72.19, the same as
Python on a 10-sequence subset. It runs at 3.8 fps on 6 CPU threads of an M5 Max, and the 672 px model runs at 8 fps
for 0.7 mSA less. Build steps, edge versions (INT8, 672 px) and latency tables are in [cpp/README.md](cpp/README.md).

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
* **CST Anti-UAV** test with no CST training. Best published there: 35.92 mSA (GlobalTrack, trained
  on CST); about 31 for trackers trained on Anti-UAV410 only (CST paper, Table 4).
* An "oracle" run (true boxes plus noise and clutter) separates tracker errors from detector errors.
* Wording: "level with" the published number unless the result clearly beats it.

## Reproduce

Python 3.12 or newer. One command reproduces both headline numbers with the public weights:

```bash
git clone https://github.com/ovbrav/thermal-drone-tracker && cd thermal-drone-tracker
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/reproduce.sh
```

On Ubuntu, first run `sudo apt-get install zsh git unzip libarchive-tools` (macOS has them already).

It downloads the detector weights from Hugging Face
([ovbrav/thermal-drone-tracker](https://huggingface.co/ovbrav/thermal-drone-tracker), 136.5 MB, sha256
`64a6758b64e7283481d149cc6006a8bc9e3bcd3a78b051ebebacb04611ffa4c4`, checked), fetches Anti-UAV410, CST
Anti-UAV and the two official toolkits from the authors' own links if they are missing (the datasets
can't be redistributed), runs the detector on both test sets into a fresh cache, runs the tracker with
the frozen `configs/tracker_tuned.json`, re-scores both with the official toolkits' own code, and
prints each number next to the expected 71.02 and 43.07 with PASS or DIFF.

Checked on 2026-12-19 from a fresh clone, with the weights pulled from Hugging Face and no earlier
detector output: PASS on both (71.02 and 43.07 from the official toolkits), and all 180 result files
byte-identical to the original run, so MPS nondeterminism did not move anything here. That run took
175 minutes with the GPU shared with another job.

It uses the active `python3` (set `PY=` to choose another) and has only been run end to end on a Mac. On an Apple M5
Max it takes about 2.5 hours, nearly all of it the detector on 202K test frames (130K + 72K) at ~26
frames/s on MPS, plus the dataset download the first time (~31 GB from Google Drive). Disk: ~33 GB for the
unpacked datasets (~65 GB peak while unpacking with the archives kept; `KEEP_ARCHIVES=0` deletes them),
under 1 GB for weights, caches and results (in `./repro`; `REPRO_DIR=` to move it).

## Run it

```bash
pip install -r requirements-ci.txt                       # enough for the tests: no torch, no GPU
python -m pytest -q tests                                # smoke tests on fake data, a few seconds
```

Training from scratch (Mac only; needs `requirements.txt`, the datasets and about a day of GPU time):

```bash
zsh scripts/download.sh                                  # datasets + official toolkits
SKIP_WAIT=1 nohup zsh scripts/mac_queue.sh &             # convert, train, detect, tune, test once
```

## Data and licences

See [DATASETS.md](DATASETS.md). Both datasets are for academic, non-commercial research; this repo
holds code and our results only, never the data. Code: MIT.

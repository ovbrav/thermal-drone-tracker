# CPU checks k2 and k4, written before they run (2026-12-22)

Frozen system throughout: cache `a410_s10_ft`, settings `configs/tracker_tuned.json`, scoring `tdt.metrics`
(matches the official toolkits). Nothing here changes the frozen settings, whatever it shows.

## k2: robustness to worse detections (`scripts/robustness.py`)

- Sets: Anti-UAV410 test (official rules) and CST Anti-UAV test (zero-shot, its own rules).
- Damage to the cached detections of every frame after frame 1, independently per frame:
  - drop: each detection removed with probability 0.05, 0.10, 0.20, 0.40;
  - jitter: centre moved by N(0, j·w) and N(0, j·h), width and height each scaled by exp(N(0, j)),
    j = 0.05, 0.10, 0.20; appearance patches left as cached;
  - false boxes: Poisson(0.1) and Poisson(0.5) extra boxes per frame, centred uniformly in the frame,
    with size, score and patch copied together from a random cached detection of the same sequence whose
    score is at or below that sequence's median detection score (the clutter-like half).
- 10 seeds per damage (0-9), random stream seeded by (seed, damage index, sequence index).
- Reported per set and damage: mSA averaged over seeds, min and max over seeds, 95% bootstrap interval
  over sequences (per-sequence SA averaged over seeds, 10,000 draws), and the paired difference against
  the undamaged run with its interval, wins and losses. The undamaged row must equal the frozen mSA
  (71.02 on A410 test, 43.07 on CST test).
- Output `results/paper-checks/robustness_damaged_detections.json`.

## k4: side-by-side clips vs SiamDT (`scripts/side_by_side.py`)

- Anti-UAV410 test. Sequences picked by score only: the 3 with our biggest per-sequence SA gain over
  SiamDT and the 3 with our biggest loss. SiamDT boxes from its released result files, read as x,y,w,h
  like `results/baselines/siamdt_test.json` (the script stops unless its per-sequence SA matches that
  file on all 120 sequences).
- Clip: the 10 s window (250 frames) with the largest (gain) or smallest (loss) sum of per-frame score
  differences, ours minus SiamDT.
- Layout: `tdt.demo.render` with the HD demo's settings (scale 3, overlays 3x, truth box shown), ours on
  the left, SiamDT on the right. Videos and `clips.json` stay outside git in `~/local/cpu_work/side_by_side`.

## 2026-12-25: robustness with 25 seeds (after-the-fact extension of k2, written before it runs)

This is an after-the-fact description of results that already exist. It changes no headline, model choice or setting.
- **What**: the k2 robustness check above, unchanged (same sets, cache, frozen configs/tracker_tuned.json, damages
  and random stream), with seeds 0-24 instead of 0-9 for tighter seed ranges.
- **Check**: seeds 0-9 run first, and their summary must reproduce every number in
  results/paper-checks/robustness_damaged_detections.json exactly before the new seeds count; otherwise the run
  stops and writes nothing.
- **Script and output**: scripts/robustness_25.py -> results/paper-checks/robustness_damaged_detections_25seeds.json.

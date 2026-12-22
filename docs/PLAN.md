# Plan

> **Historical.** This is the plan from before training started. The results are in the [README](../README.md).

Goal: level with SiamDT's 67.69 mSA on the Anti-UAV410 test set, with an honest failure analysis, a
CST Anti-UAV score with no CST training, and a 15-second demo. Estimates below are guesses until the 1-epoch probe
measures real speed.

## Week 1
1. **Download** (`scripts/download.sh`): both datasets from Google Drive (Baidu not needed) plus both
   toolkits. Check the split counts the converter prints against the paper.
2. **Re-score the baseline**: run the official toolkit on the shipped SiamDT result files. That number,
   not the one in a table, is the target.
3. **Convert** every 10th visible frame of train (about 20K images) plus every 20th drone-absent frame
   as negatives. Look at the box-size histogram: the share of drones under 8 px decides tiling.
4. **1-epoch probe** on MPS to measure speed; then the full run (20 epochs at 896 px, early stopping on
   val). Guess: 12-24 h.

## Week 2
5. **Detect** val and test once and cache (guess 4-8 h for both). If tiny drones are being missed on
   val, re-detect val with `--tile 320` and compare before touching test.
6. **Tune** the tracker on val (400 random settings, CPU, about an hour), freeze `configs/tracker_tuned.json`.
7. **Test once**, then confirm with `scripts/verify_official.sh`.
8. **Oracle run** on val: if the oracle tracker is far above ours, the detector is the bottleneck;
   if not, the tracker logic is.

## Week 3
9. **Failure analysis**: per-attribute mSA table next to SiamDT's; error-type counts; a failure reel
   (worst 5 sequences, 3 s each).
10. **Zero-shot CST Anti-UAV** test, plus false alarms per 1,000 absent frames on the clutter videos.
11. **Demo** (`tdt/demo.py`, to write): a tiny drone boxed, lost behind clutter, flagged ABSENT with the
    presence score dropping, then re-acquired with an alarm; then 3 s of failures.

## Ideas held back until the baseline exists
* Start from aerial-awareness's thermal weights instead of COCO (A/B on val only).
* Two-frame input or frame differencing for drones that are only visible when they move.
* A small re-identification embedding instead of the patch correlation.

## Work for the local models (LM Studio / Hermes on the Mac)
* Captioning the failure reel: give it the per-sequence breakdown JSON and ask for a one-line cause
  per clip ("lost at thermal crossover against a warm roof").
* Drafting the README results section from report.json (numbers are pasted, never generated).

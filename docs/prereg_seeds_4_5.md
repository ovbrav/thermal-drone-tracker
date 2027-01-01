# Seeds 4 and 5, and secondary results for every seed (written before the run, 2027-01-01)

Why: the headline is the mean of three training seeds, which estimates the spread between runs only roughly.
The attribute, ablation, absence and error results come from the released model (seed 1), the highest of the three
on Anti-UAV410.

## What runs (`scripts/mac_seeds_4_5.sh`)

1. **Seeds 4 and 5**, the same recipe as seeds 2 and 3 (`scripts/seed_runs.sh`): train, fine-tune, pick the model on
   validation, tune the tracker on validation only (400 trials), then run Anti-UAV410 test and CST test once each,
   scored with the official toolkits.
2. **Secondary results for seeds 1 to 5** (`scripts/seed_analyses.py`): ten ablations, attribute scores, the split into
   visible and absent frames, a box forced on every frame, and error counts. Each seed uses its own model and its
   own validation-tuned settings. Nothing is retuned.

## Fixed in advance

- The headline becomes the mean of all five seeds with its range and standard deviation, whether it goes up or down.
  No seed is dropped or replaced because of its score.
- The released model stays seed 1 (71.02 / 43.07), even if another seed scores higher.
- Secondary results are reported as mean and range over the five seeds, and seed 1's own numbers stay available.
- "Ahead of SiamDT on every attribute" is kept only if it holds for the five-seed mean on every attribute. The paper
  also says in how many seeds each attribute is ahead.
- "Only the motion term matters on Anti-UAV410" is kept only if the motion term lowers the score in all five seeds
  and no other part changes the five-seed mean by 0.5 points or more.
- The gap to SiamDT is also tested once on scores averaged over seeds for each video, with a paired bootstrap over videos.
- Check before anything counts: seed 1 must reproduce its published mSA, attribute, ablation, absence and error
  numbers.
- A crash is resumed, not restarted with a new seed. If only seed 4 finishes, the paper says so and uses four.
- This is an extension decided after seeing seeds 1 to 3, and the paper will say that.

## Output

`results/seeds/seeds.json` (now five seeds), `configs/tracker_tuned_seed4.json` and `_seed5.json`,
`results/seeds/analyses/seed1.json` to `seed5.json`, and `summary.json`.

# Datasets

| Dataset | What | Size | Where | Terms |
|---|---|---|---|---|
| Anti-UAV410 (Huang et al., TPAMI 2023) | 410 thermal videos, 438K boxes, 640x512, train / val / test folders, per-video attribute flags in the toolkit repo | 9.4 GB zip | [toolkit README](https://github.com/HwangBo94/Anti-UAV410): Google Drive `1zsdazmKS3mHaEZWS2BnqbYHPEcIaH5WR`, or Baidu (code `a410`) | Toolkit repo has no licence file. Data described as released publicly for academic research (Anti-UAV paper). The parent [Anti-UAV project](https://github.com/ZhaoJ9014/Anti-UAV) code is MIT. |
| CST Anti-UAV (Xie et al., ICCV 2025 workshops) | 220 thermal videos, 240K boxes, 640x512, 25 fps, 120 / 40 / 60 train / val / test | about 22 GB of downloads | [toolkit README](https://github.com/PCwenyue/CST-Anti-UAV): two Google Drive folders, or Baidu (code `nayi`) | [DATASET_TERMS.md](https://github.com/PCwenyue/CST-Anti-UAV/blob/main/DATASET_TERMS.md): academic and non-commercial research only; derivatives allowed with citation and the same terms; no commercial use without written permission. Toolkit code MIT. |

What this means for the portfolio: a public repo with our code, metrics, plots and a short demo
video is research use and fine. Do not redistribute the frames, and do not use either set inside a
company product without asking the authors.

## Published numbers we compare against

* **Anti-UAV410:** SiamDT scores 68.19 when we re-score its released result files with the official code (67.69
  as retrained by the CST Anti-UAV authors). The best published number we found is MCATrack's 69.18, which can't be re-scored because its
  result files aren't released. The full list is in the README.
* **CST Anti-UAV:** GlobalTrack 35.92 and SiamDT 35.84, both trained on CST; 30.96 and 30.95 when trained on
  Anti-UAV410 only, which is our setting.

## Metric

Per frame: IoU with the true box when the drone is visible (0 if we gave no box); 1 for reporting no
box when it is absent, 0 for drawing one. SA averages frames in a sequence; mSA averages sequences.
The two toolkits differ only in whether a one-element prediction counts as "absent" (Anti-UAV410 yes,
CST no). Neither applies the extra penalty some Anti-UAV challenge years used.

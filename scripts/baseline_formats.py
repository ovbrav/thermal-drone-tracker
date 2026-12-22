"""Box format of the released Anti-UAV410 baseline result files, and their test mSA read the right way.

Every tracker folder (text or JSON result files) under raw/a410_tracking_results/tracking_results/{Defaults,
Trained_with_antiuav410} is scored on the 120 test sequences with the untouched official toolkit
(ExperimentAntiUAV410.eval) twice: rows read as x,y,w,h (toolkit mode 1, how siamdt_test.json read them) and
rows read as x1,y1,x2,y2 (converted to x,y,w,h). The format is called x1y1x2y2 when every row with a box
has x2 > x1 and y2 > y1 and that reading scores higher; results/baselines/siamdt_test.json is not changed.

    python scripts/baseline_formats.py --out results/paper-checks/baseline_formats.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

D = Path(os.environ.get("TDT_DATA", Path.home() / "datasets/thermal-drone-tracker"))
RAW = D / "raw/a410_tracking_results/tracking_results"
TK = D / "_toolkits/Anti-UAV410"


def read_rows(f: Path) -> list[list[float]]:
    txt = f.read_text()
    if txt.lstrip().startswith("{"):
        return [list(map(float, r[:4])) if len(r) >= 4 else [] for r in json.loads(txt)["res"]]
    rows = []
    for line in f.read_text().splitlines():
        vals = [float(v) for v in re.split(r"[,\s]+", line.strip()) if v]
        rows.append(vals[:4] if len(vals) >= 4 and all(np.isfinite(vals[:4])) else [])
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/paper-checks/baseline_formats.json"))
    a = ap.parse_args(argv)
    published = json.loads(Path("results/baselines/siamdt_test.json").read_text())["other_trackers_test_mSA"]
    sys.path.insert(0, str(TK))
    cwd = os.getcwd()
    os.chdir(TK)
    from experiments import ExperimentAntiUAV410

    with contextlib.redirect_stdout(io.StringIO()):
        e = ExperimentAntiUAV410(root_dir=str(D / "raw/AntiUAV410"), subset="test")
    seqs = list(zip(e.dataset.seq_names, e.dataset, strict=True))
    out = {}
    for group in ("Defaults", "Trained_with_antiuav410"):
        for tdir in sorted((RAW / group).iterdir()):
            if not tdir.is_dir():
                continue
            files, used = {}, None
            for cand in [tdir, *sorted(p for p in tdir.rglob("*") if p.is_dir())]:  # some ship files in a subfolder
                files = {f.stem: f for f in cand.glob("*.txt")}
                if all(n in files for n, _ in seqs):
                    used = cand
                    break
            if used is None:
                out[f"{group}/{tdir.name}"] = {"scored": False, "reason": "no text file for every test sequence"}
                continue
            sa_xywh, sa_xyxy, ordered, boxes = [], [], 0, 0
            for name, (_, label) in seqs:
                rows = read_rows(files[name])
                xyxy = []
                for r in rows:
                    if r and (r[2] or r[3]):
                        boxes += 1
                        ordered += r[2] > r[0] and r[3] > r[1]
                        xyxy.append([r[0], r[1], r[2] - r[0], r[3] - r[1]])
                    else:
                        xyxy.append(r)
                sa_xywh.append(e.eval(rows, label))
                sa_xyxy.append(e.eval(xyxy, label))
            m1, m2 = round(100 * float(np.mean(sa_xywh)), 2), round(100 * float(np.mean(sa_xyxy)), 2)
            all_ordered = boxes > 0 and ordered == boxes
            fmt = "x1y1x2y2" if all_ordered and m2 > m1 else "xywh"
            out[f"{group}/{tdir.name}"] = {
                "scored": True,
                "files_from": str(used.relative_to(RAW)),
                "format": fmt,
                "mSA_read_as_xywh": m1,
                "mSA_read_as_x1y1x2y2": m2,
                "mSA_right_format": m2 if fmt == "x1y1x2y2" else m1,
                "rows_with_x2_gt_x1_and_y2_gt_y1": round(ordered / boxes, 4) if boxes else None,
                "in_siamdt_test_json": published.get(f"{group}/{tdir.name}"),
                "misread_in_siamdt_test_json": fmt == "x1y1x2y2",
            }
            print(tdir.name, group, out[f"{group}/{tdir.name}"]["format"], m1, m2, flush=True)
    os.chdir(cwd)
    res = {
        "note": __doc__.split("\n\n")[1],
        "siam_rcnn_trained_with_antiuav410": "no Siam R-CNN folder under Trained_with_antiuav410; only Defaults/SiamRCNN",
        "misread": sorted(k for k, v in out.items() if v.get("misread_in_siamdt_test_json")),
        "trackers": out,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print("misread:", res["misread"])


if __name__ == "__main__":
    main()

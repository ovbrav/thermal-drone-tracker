"""The paper's secondary results for every training seed, from cached detections (no detector, no retuning).

The ablation, attribute, absence and error results were first run on the released model (seed 1) only. This
repeats them for each seed with that seed's own model and its own validation-tuned tracker settings.
Plan, written before it ran: docs/prereg_seeds_4_5.md.

    python scripts/seed_analyses.py run --seeds 1 2 3    -> results/seeds/analyses/seed<k>.json
    python scripts/seed_analyses.py summary              -> results/seeds/analyses/summary.json

Seed 1 must first reproduce the published numbers (mSA, attributes, ablation rows, absence split, error counts);
otherwise the run stops. Existing seed files are skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from cpu_analyses import OFF, paired  # noqa: E402

from tdt.data import load_split  # noqa: E402
from tdt.detect import ROOT, load_cache  # noqa: E402
from tdt.metrics import breakdown  # noqa: E402
from tdt.run import load_config, variant_for  # noqa: E402
from tdt.tracker import track_cached  # noqa: E402

OUT = REPO / "results/seeds/analyses"
SETS = {
    "AntiUAV410_test": ("AntiUAV410", "Anti-UAV410"),
    "CST_test": ("CST-AntiUAV", "CST-Anti-UAV"),
}
CONFIGS = {"frozen": {}, "box on every frame": {"present": 0.0, "coast": 10**9}} | OFF
TOTALS = ("frames", "visible_frames", "absent_frames", "missed_frames", "wrong_object_frames",
          "low_iou_frames", "false_alarm_frames")
# Columns 0-10 of the CST toolkit's flag files, named as in its experiments/cstanti_uav.py (att_name); tdt.data
# reads the ten Anti-UAV410 flags only. Column 11 is not an attribute: it counts how many of columns 0-5 are set.
CST_ATTRIBUTES = ("OC", "OV", "SV", "TC", "DBC", "CDB", "FM", "TS", "SS", "MS", "NS")
_G = {}


def seed_files(k: int) -> tuple[str, Path]:
    """(detection cache name, tracker settings) of a seed."""
    if k == 1:
        return "a410_s10_ft", REPO / "configs/tracker_tuned.json"
    picked = (ROOT / f"runs/a410_s10_seed{k}/picked.txt").read_text().strip()
    return picked, REPO / f"configs/tracker_tuned_seed{k}.json"


def cst_flags(text: str) -> dict[str, int]:
    v = [int(float(x)) for x in text.replace(",", " ").split()]
    if len(v) != 12 or v[11] != sum(v[:6]) or not set(v[:11]) <= {0, 1}:
        raise ValueError(f"unexpected CST attribute line: {text!r}")
    return dict(zip(CST_ATTRIBUTES, v))


def _init(name: str, cache: str, config: str) -> None:
    folder, toolkit = SETS[name]
    root, att = ROOT / "raw" / folder / "test", ROOT / "_toolkits" / toolkit / "annos/test/att"
    seqs = load_split(root, att)
    if name == "CST_test":
        for s in seqs:
            s.attributes = cst_flags((att / f"{s.name}.txt").read_text())
    _G.update(seqs=seqs, variant=variant_for(seqs), cache=ROOT / "cache" / cache / folder / "test",
              cfg=load_config(Path(config)))


def _one(args):
    i, overrides = args
    s = _G["seqs"][i]
    boxes, _ = track_cached(s.init_box, load_cache(_G["cache"] / f"{s.name}.npz"), replace(_G["cfg"], **overrides))
    return breakdown(boxes, s, _G["variant"])


def split_numbers(rows: list[dict]) -> dict:
    vis = [r["mean_iou_visible"] for r in rows if r["visible_frames"]]
    ab = [r["absent_accuracy"] for r in rows if r["absent_frames"]]
    return {"mSA": round(100 * float(np.mean([r["sa"] for r in rows])), 2),
            "visible_iou": round(100 * float(np.mean(vis)), 2),
            "absent_correct": round(100 * float(np.mean(ab)), 2) if ab else None}


def one_set(name: str, cache: str, config: Path, workers: int) -> dict:
    _init(name, cache, str(config))
    seqs = _G["seqs"]
    rows = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(name, cache, str(config))) as ex:
        for label, ov in CONFIGS.items():
            rows[label] = list(ex.map(_one, [(i, ov) for i in range(len(seqs))], chunksize=4))
            print(name, cache, label, split_numbers(rows[label])["mSA"], flush=True)
    sa = {k: np.array([r["sa"] for r in v]) for k, v in rows.items()}
    names = [s.name for s in seqs]
    out = {"sequences": len(seqs), "frozen": split_numbers(rows["frozen"]),
           "box_on_every_frame": split_numbers(rows["box on every frame"]),
           "errors": {t: int(sum(r[t] for r in rows["frozen"])) for t in TOTALS},
           "ablation": {k: {"mSA": round(100 * float(sa[k].mean()), 2), "vs_frozen": paired(sa[k], sa["frozen"])} for k in OFF},
           "attributes": {}}
    atts = {a: [i for i, s in enumerate(seqs) if s.attributes.get(a)] for a in sorted({a for s in seqs for a in s.attributes})}
    siam = None
    if name == "AntiUAV410_test":
        sd = json.loads((REPO / "results/baselines/siamdt_test.json").read_text())["per_sequence_SA"]
        siam = np.array([sd[n] for n in names])
        out["vs_siamdt"] = paired(sa["frozen"], siam)
    for a, idx in atts.items():
        if idx:
            out["attributes"][a] = {"sequences": len(idx), "mSA": round(100 * float(sa["frozen"][idx].mean()), 2)}
            if siam is not None:
                out["attributes"][a]["vs_siamdt"] = paired(sa["frozen"][idx], siam[idx])
    out["per_sequence_SA"] = dict(zip(names, [float(v) for v in sa["frozen"]]))
    return out


def check_seed1(sets: dict) -> None:
    """Seed 1 is the released model: every number already published for it must come out the same."""
    abl = json.loads((REPO / "results/paper-checks/ablation.json").read_text())["rows"]
    pres = json.loads((REPO / "results/paper-checks/presence.json").read_text())
    bad = []
    for name, (folder, _) in SETS.items():
        r = sets[name]
        want = {"frozen mSA": (r["frozen"]["mSA"], abl[name]["frozen_mSA"])}
        want |= {k: (r["ablation"][k]["mSA"], abl[name]["off"][k]["mSA"]) for k in OFF}
        for mine, theirs in (("frozen", "frozen"), ("box_on_every_frame", "presence_on")):
            p = pres[folder][theirs]
            want[f"{mine} visible IoU"] = (r[mine]["visible_iou"], p["mean_iou_visible"])
            want[f"{mine} absent"] = (r[mine]["absent_correct"], p["absent_no_box_fraction"])
        rep = "a410_test_report.json" if folder == "AntiUAV410" else "cst_test_report.json"
        rep = json.loads((REPO / "results/summary" / rep).read_text())
        tot = rep["frame_totals"]
        atts = rep.get("per_attribute_official_cst") or rep["per_attribute"]
        scale = 100 if folder == "AntiUAV410" else 1
        want |= {f"attribute {a}": (r["attributes"][a]["mSA"], scale * v["mSA"]) for a, v in atts.items()}
        want |= {t: (r["errors"][t], tot[t]) for t in TOTALS}
        bad += [f"{name} {k}: got {a}, published {b}" for k, (a, b) in want.items() if not math.isclose(a, b, abs_tol=0.0101)]
    if bad:
        raise SystemExit("seed 1 does not reproduce the published numbers:\n" + "\n".join(bad))


def over(values: list[float]) -> dict:
    return {"mean": round(float(np.mean(values)), 2), "min": min(values), "max": max(values),
            "sd": round(float(np.std(values, ddof=1)), 2) if len(values) > 1 else None}


def summary() -> dict:
    files = sorted(OUT.glob("seed[0-9]*.json"), key=lambda p: int(p.stem[4:]))
    runs = [json.loads(p.read_text()) for p in files]
    out = {"seeds": [r["seed"] for r in runs], "rows": {}}
    for name in SETS:
        rs = [r["sets"][name] for r in runs]
        row = {k: {m: over([r[k][m] for r in rs]) for m in ("mSA", "visible_iou", "absent_correct")}
               for k in ("frozen", "box_on_every_frame")}
        row["errors"] = {t: over([r["errors"][t] for r in rs]) for t in TOTALS}
        row["ablation_change"] = {k: over([r["ablation"][k]["vs_frozen"]["diff_mSA"] for r in rs])
                                  | {"seeds_with_loss": sum(r["ablation"][k]["vs_frozen"]["diff_mSA"] < 0 for r in rs)} for k in OFF}
        row["attributes"] = {}
        for a in rs[0]["attributes"]:
            row["attributes"][a] = over([r["attributes"][a]["mSA"] for r in rs])
            if "vs_siamdt" in rs[0]["attributes"][a]:
                d = [r["attributes"][a]["vs_siamdt"]["diff_mSA"] for r in rs]
                row["attributes"][a]["minus_siamdt"] = over(d) | {"seeds_ahead": sum(x > 0 for x in d)}
        if "vs_siamdt" in rs[0]:
            sd = json.loads((REPO / "results/baselines/siamdt_test.json").read_text())["per_sequence_SA"]
            names = list(rs[0]["per_sequence_SA"])
            mean_sa = np.mean([[r["per_sequence_SA"][n] for n in names] for r in rs], axis=0)
            row["seed_averaged_vs_siamdt"] = paired(mean_sa, np.array([sd[n] for n in names]))
        out["rows"][name] = row
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=["run", "summary"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.job == "summary":
        (OUT / "summary.json").write_text(json.dumps(summary(), indent=1) + "\n")
        print("wrote", OUT / "summary.json")
        return
    for k in a.seeds:
        p = OUT / f"seed{k}.json"
        if p.exists():
            print("exists, skipped:", p)
            continue
        cache, config = seed_files(k)
        sets = {n: one_set(n, cache, config, int(os.environ.get("CPU_WORKERS", 4))) for n in SETS}
        if k == 1:
            check_seed1(sets)
        p.write_text(json.dumps({"seed": k, "model": cache, "config": config.name, "sets": sets}, indent=1) + "\n")
        print("wrote", p, flush=True)


if __name__ == "__main__":
    main()

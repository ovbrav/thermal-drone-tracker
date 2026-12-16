"""Results table and per-attribute chart, ours next to a published baseline, from report.json files.

    python -m tdt.report --ours results/a410_s10/AntiUAV410/test/tracker_tuned/report.json \
        --baseline results/baselines/siamdt_test.json --name SiamDT --out docs/results

Writes <out>.md (overall mSA, per-attribute mSA, where points were lost, false alarms) and <out>.png
(per-attribute bars). Wording follows the repo rule: "level with" within 1 point either way, "above" or
"below" otherwise, never "beats" for a gap inside run-to-run noise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tdt.data import ATTRIBUTE_NAMES, ATTRIBUTES


def verdict(ours: float, base: float, tie: float = 1.0) -> str:
    d = 100 * (ours - base)
    if abs(d) <= tie:
        return f"level with ({d:+.2f})"
    return f"{'above' if d > 0 else 'below'} by {abs(d):.2f}"


def table(ours: dict, base: dict | None, name: str) -> str:
    pct = lambda v: f"{100 * v:.2f}" if v is not None else "n/a"
    hdr = "| | Ours |" + (f" {name} | Gap |" if base else "")
    sep = "|---|---|" + ("---|---|" if base else "")
    rows = [hdr, sep]
    b_all = base.get("mSA") if base else None
    rows.append(f"| **Overall mSA** ({ours['sequences']} videos) | **{pct(ours['mSA'])}** |"
                + (f" {pct(b_all)} | {verdict(ours['mSA'], b_all)} |" if base else ""))
    for att in ATTRIBUTES:
        o = ours.get("per_attribute", {}).get(att)
        if not o:
            continue
        b = (base or {}).get("per_attribute", {}).get(att, {}).get("mSA")
        rows.append(f"| {ATTRIBUTE_NAMES[att]} ({o['sequences']}) | {pct(o['mSA'])} |"
                    + (f" {pct(b)} | {100 * (o['mSA'] - b):+.2f} |" if base and b is not None else (" n/a | |" if base else "")))
    return "\n".join(rows)


def losses(ours: dict) -> str:
    t, fa = ours.get("frame_totals", {}), ours.get("false_alarms_per_1000_absent_frames", {})
    if not t:
        return ""
    lines = ["| Where frames went wrong | Frames |", "|---|---|"]
    for k, label in (("missed_frames", "Drone visible, we said absent"),
                     ("false_alarm_frames", "Drone absent, we drew a box"),
                     ("wrong_object_frames", "Box on the wrong object"),
                     ("low_iou_frames", "Right object, loose box (IoU < 0.5)")):
        lines.append(f"| {label} | {t.get(k, 0):,} of {t.get('frames', 0):,} |")
    lines += ["", "| False alarms per 1,000 drone-absent frames | Value |", "|---|---|"]
    lines += [f"| {k.replace('_', ' ')} | {v} |" for k, v in fa.items()]
    return "\n".join(lines)


def chart(ours: dict, base: dict | None, name: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    atts = [a for a in ATTRIBUTES if a in ours.get("per_attribute", {})]
    x = np.arange(len(atts))
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    w = 0.38 if base else 0.6
    ax.bar(x - (w / 2 if base else 0), [100 * ours["per_attribute"][a]["mSA"] for a in atts], w, label="Ours", color="#2f7ed8")
    if base:
        ax.bar(x + w / 2, [100 * base.get("per_attribute", {}).get(a, {}).get("mSA", 0) for a in atts], w,
               label=name, color="#b0b0b0")
    ax.set_xticks(x, atts)
    ax.set_ylabel("mSA")
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("State accuracy by attribute (Anti-UAV410 test)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)


def normalise(rep: dict) -> dict:
    """Accept a report.json (fractions, key "mSA") or a results/baselines file (percent, "mSA_official_toolkit")."""
    m = rep.get("mSA", rep.get("mSA_official_toolkit"))
    scale = 100.0 if m is not None and m > 1 else 1.0
    out = dict(rep)
    out["mSA"] = m / scale if m is not None else None
    out["per_attribute"] = {k: dict(v, mSA=v["mSA"] / scale) for k, v in rep.get("per_attribute", {}).items()}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, default=None)
    ap.add_argument("--name", default="SiamDT")
    ap.add_argument("--out", type=Path, default=Path("docs/results"))
    ap.add_argument("--no-chart", action="store_true")
    a = ap.parse_args(argv)
    ours = normalise(json.loads(a.ours.read_text()))
    base = normalise(json.loads(a.baseline.read_text())) if a.baseline else None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    md = "\n\n".join(x for x in (table(ours, base, a.name), losses(ours)) if x) + "\n"
    a.out.with_suffix(".md").write_text(md)
    if not a.no_chart:
        chart(ours, base, a.name, a.out.with_suffix(".png"))
    print(md)


if __name__ == "__main__":
    main()

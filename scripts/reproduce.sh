#!/usr/bin/env bash
# Reproduce both headline numbers from scratch with the public weights, in one command:
#   zsh scripts/reproduce.sh        (or: bash scripts/reproduce.sh)
#
#  1. download the detector weights from Hugging Face (ovbrav/thermal-drone-tracker) and check the sha256
#  2. fetch Anti-UAV410, CST Anti-UAV and the two official toolkits if they are missing (scripts/download.sh;
#     the datasets can't be redistributed, so they come from the authors' own links)
#  3. run the detector on both test sets into a fresh cache ("repro"), never reusing an old one
#  4. run the tracker with the frozen settings in configs/tracker_tuned.json
#  5. re-score both result sets with the official toolkits' own code
#  6. print the numbers next to the expected 71.02 and 43.07 with PASS or DIFF
#
# Env: TDT_DATA (datasets, default ~/datasets/thermal-drone-tracker), REPRO_DIR (weights, caches and
# results, default ./repro), PY (python with requirements.txt installed), DEVICE (mps / cuda / cpu).
# Time on an Apple M5 Max: about 2.5 h, nearly all of it the detector (202K frames at ~26 frames/s on MPS), plus the
# dataset download if needed. Disk: ~0.6 GB here, plus ~33 GB for the two unpacked datasets.
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
D=${TDT_DATA:-$HOME/datasets/thermal-drone-tracker}
WORK=${REPRO_DIR:-$REPO/repro}
PY=${PY:-$(command -v python3)}
HF_REPO=ovbrav/thermal-drone-tracker
WEIGHTS_FILE=thermal-drone-tracker-rfdetr-large.pth
WEIGHTS_SHA256=64a6758b64e7283481d149cc6006a8bc9e3bcd3a78b051ebebacb04611ffa4c4
EXPECT_A410=71.02
EXPECT_CST=43.07
export TDT_DATA=$D PY PYTHONPATH=$REPO
cd "$REPO"
mkdir -p "$WORK/weights" "$WORK/cache" "$WORK/results"
START=$(date +%s)
step() { echo; echo "== $* ($(( ($(date +%s) - START) / 60 )) min in)"; }

"$PY" -c "import rfdetr, cv2, numpy" 2>/dev/null || {
  echo "Python at $PY lacks the requirements: pip install -r requirements.txt, then rerun (or set PY=...)" >&2; exit 1; }

for tool in zsh git unzip bsdtar; do
  command -v $tool >/dev/null 2>&1 || {
    echo "missing: $tool (Ubuntu: sudo apt-get install zsh git unzip libarchive-tools)" >&2; exit 1; }
done

step "1/6 weights from huggingface.co/$HF_REPO"
W=$WORK/weights/$WEIGHTS_FILE
if [ ! -f "$W" ]; then
  if command -v hf >/dev/null 2>&1; then
    hf download "$HF_REPO" "$WEIGHTS_FILE" --local-dir "$WORK/weights" >/dev/null
  else
    curl -fL --retry 3 -o "$W.part" "https://huggingface.co/$HF_REPO/resolve/main/$WEIGHTS_FILE" || {
      echo "could not download the weights from huggingface.co" >&2; exit 1; }
    mv "$W.part" "$W"
  fi
fi
if command -v shasum >/dev/null 2>&1; then GOT=$(shasum -a 256 "$W" | cut -d' ' -f1); else GOT=$(sha256sum "$W" | cut -d' ' -f1); fi
if [ "$GOT" != "$WEIGHTS_SHA256" ]; then echo "sha256 mismatch for $W: $GOT" >&2; exit 1; fi
echo "sha256 OK $GOT"

step "2/6 datasets and official toolkits in $D"
if [ ! -d "$D/raw/AntiUAV410/test" ] || [ ! -d "$D/_toolkits/Anti-UAV410" ]; then zsh scripts/download.sh a410; fi
if [ ! -d "$D/raw/CST-AntiUAV/test" ] || [ ! -d "$D/_toolkits/CST-Anti-UAV" ]; then zsh scripts/download.sh cst; fi

DEV_ARG=""; [ -n "${DEVICE:-}" ] && DEV_ARG="--device $DEVICE"
for DS in AntiUAV410 CST-AntiUAV; do
  step "3/6 detector on $DS test (cache: $WORK/cache/repro)"
  # shellcheck disable=SC2086
  "$PY" -m tdt.detect --root "$D/raw/$DS" --split test --name repro --weights "$W" --out "$WORK/cache" $DEV_ARG 2>&1 \
    | grep -v -i "warning" || true
  N=$(ls "$WORK/cache/repro/$DS/test" | wc -l | tr -d ' ')
  EXP=120; [ "$DS" = CST-AntiUAV ] && EXP=60
  if [ "$N" -ne "$EXP" ]; then
    echo "detector cache for $DS has $N sequences, expected all of them" >&2; exit 1; fi
  step "4/6 tracker (configs/tracker_tuned.json) on $DS test"
  "$PY" -m tdt.run --root "$D/raw/$DS" --split test --cache repro --cache-root "$WORK/cache" \
    --config configs/tracker_tuned.json --out "$WORK/results" | head -1
done
RES_A410=$WORK/results/repro/AntiUAV410/test/tracker_tuned
RES_CST=$WORK/results/repro/CST-AntiUAV/test/tracker_tuned

step "5/6 official toolkits"
A410=$(zsh scripts/verify_official.sh "$RES_A410" test | sed -n 's/.*mSA on test: \([0-9.]*\).*/\1/p')
CST=$( (cd "$D/_toolkits/CST-Anti-UAV" && "$PY" - "$D/raw/CST-AntiUAV" "$RES_CST" <<'PYEOF'
import sys, os, json
import numpy as np
from experiments import ExperimentCSTAntiUAV   # the CST toolkit's own scoring code, untouched
root, res = sys.argv[1:]
e = ExperimentCSTAntiUAV(root_dir=root, subset="test")
sa = [e.eval(json.load(open(os.path.join(res, n + ".txt")))["res"], lab)
      for n, (_, lab) in zip(e.dataset.seq_names, e.dataset)]
print(f"{100 * np.mean(sa):.2f}")
PYEOF
) | tail -1)

step "6/6 result"
verdict() { awk -v g="$1" -v e="$2" 'BEGIN { d = g - e; printf "%s  (got %.2f, expected %.2f, difference %+.2f)\n", (d < 0.005 && d > -0.005) ? "PASS" : "DIFF", g, e, d }'; }
echo "Anti-UAV410 test, official toolkit mSA:  $(verdict "$A410" $EXPECT_A410)"
echo "CST Anti-UAV test, official toolkit mSA: $(verdict "$CST" $EXPECT_CST)"
echo "Result files: $RES_A410 and $RES_CST. Total time: $(( ($(date +%s) - START) / 60 )) min."

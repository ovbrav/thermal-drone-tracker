#!/bin/zsh
# Re-score our result files with the UNTOUCHED official Anti-UAV410 toolkit, so any published number
# comes from their code, not ours. Usage: zsh scripts/verify_official.sh RESULTS_DIR [test|val]
set -eu
RES=${1:?results dir with <sequence>.txt files}; RES=${RES:A}; SPLIT=${2:-test}   # absolute: we cd below
D=${TDT_DATA:-$HOME/datasets/thermal-drone-tracker}
PY=${PY:-"$HOME/Library/Mobile Documents/com~apple~CloudDocs/drone test /drone-detector/.venv-rfdetr/bin/python"}
cd $D/_toolkits/Anti-UAV410
"$PY" -c "import shapely, matplotlib, wget" 2>/dev/null || "$PY" -m pip -q install shapely matplotlib wget 2>/dev/null \
  || uv pip install -q --python "$PY" shapely matplotlib wget
"$PY" - "$D/raw/AntiUAV410" "$SPLIT" "$(cd "$RES" && pwd)" <<'PY'
import sys, json, os, numpy as np
from experiments import ExperimentAntiUAV410
root, split, res = sys.argv[1:]
e = ExperimentAntiUAV410(root_dir=root, subset=split)
sa = []
for s, (_, label) in enumerate(e.dataset):
    name = e.dataset.seq_names[s]
    with open(os.path.join(res, name + ".txt")) as f:
        sa.append(e.eval(json.load(f)["res"], label))
print(f"official toolkit mSA on {split}: {100*np.mean(sa):.2f} over {len(sa)} sequences")
PY

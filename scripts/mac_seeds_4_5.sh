#!/bin/zsh
# Two more training seeds, and the paper's secondary results for every seed. Plan: docs/prereg_seeds_4_5.md
#   PY=<python with requirements.txt> zsh scripts/mac_seeds_4_5.sh
# About 40 h of GPU. Resumable: run it again after a stop. Nothing is deleted except this run's own older
# per-epoch checkpoints (as in seed_runs.sh). The released model and its settings are not touched.
set -u
cd "${0:A:h}/.." || exit 1
export PY=${PY:?set PY to a Python with requirements.txt installed} PYTHONPATH=$PWD
D=${TDT_DATA:-$HOME/datasets/thermal-drone-tracker}; mkdir -p $D/_logs
A=$D/_logs/seed_analyses.log
# CPU only, lowest priority, beside the training: seeds 1-3 are already trained.
CPU_WORKERS=4 nice -n 19 "$PY" scripts/seed_analyses.py run --seeds 1 2 3 >> $A 2>&1 &
cpu=$!
SEEDS="4 5" zsh scripts/seed_runs.sh || { print "seed_runs stopped, see $D/_logs/seeds.log" >&2; exit 1; }
wait $cpu || { print "analyses of seeds 1-3 stopped, see $A" >&2; exit 1; }
"$PY" scripts/seed_analyses.py run --seeds 4 5 >> $A 2>&1 && "$PY" scripts/seed_analyses.py summary >> $A 2>&1 || { print "analyses stopped, see $A" >&2; exit 1; }
print "ALL DONE"

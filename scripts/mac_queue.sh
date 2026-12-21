#!/bin/zsh
# The whole Anti-UAV410 run, in order, on the Mac Studio. Waits until aerial-awareness's queue and
# training are finished, so it never competes with them for the GPU.
#   nohup zsh scripts/mac_queue.sh > ~/datasets/thermal-drone-tracker/_logs/queue.out 2>&1 &
# Knobs (env): NAME run/model/cache name (default a410_s10); DATA COCO set under coco/ (default a410_s10,
# independent of NAME); SKIP_WAIT=1 skip the aerial-awareness wait; SKIP_PROBE=1 skip the timing probe;
# TRAIN_ARGS extra tdt.train args; COMPARE_RUN an earlier run: after training, whichever of NAME and
# COMPARE_RUN has the higher best val EMA mAP50-95 is used for detect/tune/test (caches/results under its name).
# Low-LR fine-tune from an earlier run's best weights, e.g.:
#   NAME=a410_s10_ft COMPARE_RUN=a410_s10 SKIP_WAIT=1 SKIP_PROBE=1 TRAIN_ARGS="--weights .../checkpoint_best_ema.pth
#     --lr 1e-5 --lr-encoder 1.5e-5 --epochs 5 --patience 5 --skip-best 0" nohup zsh scripts/mac_queue.sh ... &
set -u
D=$HOME/datasets/thermal-drone-tracker
PY=${PY:-python3}; export PY   # a Python with requirements.txt installed
"$PY" -c "import rfdetr" 2>/dev/null || { print "$PY has no rfdetr: set PY to a Python with requirements.txt installed" >&2; exit 1; }
A410=$D/raw/AntiUAV410; CST=$D/raw/CST-AntiUAV
NAME=${NAME:-a410_s10}; DATA=${DATA:-a410_s10}; COMPARE_RUN=${COMPARE_RUN:-}; TRAIN_ARGS=${TRAIN_ARGS:-}
mkdir -p $D/_logs; LOG=$D/_logs/queue.log
log() { print -r -- "$(date '+%F %T') $*" >> $LOG; }
# rfdetr keeps every checkpoint_<epoch>.ckpt when checkpoint_interval=1 (save_top_k=-1): full Lightning
# state, ~GBs each. While a run trains, keep only the 2 newest (newest may be mid-write); best_*.pth untouched.
prune_loop() {  # prune_loop <run_dir> <pid>
  while kill -0 $2 2>/dev/null; do
    ls -t $1/checkpoint_[0-9]*.ckpt 2>/dev/null | tail -n +3 | while read -r f; do rm -f -- "$f"; done
    sleep 120
  done
}
train() {  # train <name> <log> <args...>: runs tdt.train with pruning alongside
  local n=$1 l=$2; shift 2
  caffeinate -i "$PY" -m tdt.train --data $D/coco/$DATA --name $n "$@" >> $l 2>&1 &
  local pid=$!; prune_loop $D/runs/$n $pid &
  wait $pid
}
free_gb() { df -g $D | awk 'NR==2{print $4}'; }
cd "${0:A:h}/.." || exit 1
if [[ ${SKIP_WAIT:-0} != 1 ]]; then
log "armed: waiting for aerial-awareness jobs to finish"
while pgrep -f "aerial\.(train_core|evaluate|persistence)|queue_thermal_v2|_tools/queue|supervise2|final_score" >/dev/null; do sleep 300; done
log "Mac is free"
fi

[[ -f $D/coco/$DATA/stats.json ]] || { log "build COCO"; "$PY" -m tdt.to_coco --root $A410 --out $D/coco/$DATA >> $LOG 2>&1; }
if [[ ${SKIP_PROBE:-0} != 1 ]]; then
  log "1-epoch timing probe"   # measures real MPS speed before committing to the long run
  train probe $D/_logs/probe.log --epochs 1
fi
log "train $NAME ${TRAIN_ARGS}"
train $NAME $D/_logs/train_$NAME.log --resume ${=TRAIN_ARGS} \
  || log "training exited non-zero, see train_$NAME.log"
# Best val EMA mAP50-95 of a run (epochs before its --skip-best excluded, as checkpoint_best_ema does).
best_map() {
  "$PY" - $D/runs/$1 <<'PYEOF'
import csv, json, sys
from pathlib import Path
r = Path(sys.argv[1]); skip = json.loads((r / "training_config.json").read_text()).get("skip_best_epochs", 0) if (r / "training_config.json").exists() else 0
v = [float(x["val/ema_mAP_50_95"]) for x in csv.DictReader(open(r / "metrics.csv")) if x.get("val/ema_mAP_50_95") and int(x["epoch"]) >= (skip or 0)] if (r / "metrics.csv").exists() else []
print(max(v) if v else -1)
PYEOF
}
USE=$NAME
if [[ -n $COMPARE_RUN ]]; then
  a=$(best_map $NAME); b=$(best_map $COMPARE_RUN)
  if [[ ! -f $D/models/$NAME-rfdetr-large.pth ]] || (( b > a )); then USE=$COMPARE_RUN; fi
  log "model pick: $NAME best val mAP50-95 $a vs $COMPARE_RUN $b -> using $USE"
fi
W=$D/models/$USE-rfdetr-large.pth
[[ -f $W ]] || { log "no model $W, stopping"; exit 1; }
for split in val test; do
  log "detect $split"; caffeinate -i "$PY" -m tdt.detect --root $A410 --split $split --weights $W --name $USE >> $D/_logs/detect.log 2>&1
done
log "oracle yardstick on val"; "$PY" -m tdt.detect --root $A410 --split val --detector oracle --name oracle >> $D/_logs/detect.log 2>&1
log "tune on val"; "$PY" -m tdt.tune --root $A410 --cache $USE --trials 400 --out configs/tracker_tuned.json >> $LOG 2>&1
git add configs/tracker_tuned.json && git commit -qm "Freeze tracker settings tuned on Anti-UAV410 val" || true
log "TEST, once"
"$PY" -m tdt.run --root $A410 --split test --cache $USE --config configs/tracker_tuned.json \
  --att-dir $D/_toolkits/Anti-UAV410/annos/test/att >> $LOG 2>&1
zsh scripts/verify_official.sh results/$USE/AntiUAV410/test/tracker_tuned test >> $LOG 2>&1
# CST arrives as a split zip (.z01-.z10 + .zip). Unpack only now, after training, and only with room to spare.
# Streams the parts through bsdtar (no joined copy). Parts are kept unless CST_DELETE_PARTS=1.
if [[ ! -d $CST/test && -f $CST/CST-AntiUAV.zip ]]; then
  if (( $(free_gb) > 30 )); then
    log "unpack CST ($(free_gb) GB free)"; rm -rf $D/raw/_cst_tmp; mkdir -p $D/raw/_cst_tmp
    ( cd $CST && cat CST-AntiUAV.z[0-9][0-9] CST-AntiUAV.zip ) | bsdtar -xf - -C $D/raw/_cst_tmp >> $LOG 2>&1
    n=$(find $D/raw/_cst_tmp -type f | wc -l | tr -d ' ')
    if (( n >= 246000 )) && [[ -d $D/raw/_cst_tmp/CST-AntiUAV/CST-AntiUAV/test ]]; then
      mv $D/raw/_cst_tmp/CST-AntiUAV/CST-AntiUAV/{train,val,test} $CST/ && rm -rf $D/raw/_cst_tmp
      log "CST unpacked: $n files"
      [[ ${CST_DELETE_PARTS:-0} == 1 ]] && rm -f $CST/CST-AntiUAV.z[0-9][0-9] $CST/CST-AntiUAV.zip && log "CST parts deleted"
    else
      log "CST unpack incomplete ($n files), left in raw/_cst_tmp"
    fi
  else
    log "skip CST unpack: only $(free_gb) GB free (need >30)"
  fi
fi
if [[ -d $CST/test ]]; then
  log "CST, no CST training"; caffeinate -i "$PY" -m tdt.detect --root $CST --split test --weights $W --name $USE >> $D/_logs/detect.log 2>&1
  "$PY" -m tdt.run --root $CST --split test --cache $USE --config configs/tracker_tuned.json >> $LOG 2>&1
fi
log "QUEUE DONE"

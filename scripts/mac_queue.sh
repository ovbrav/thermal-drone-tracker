#!/bin/zsh
# The whole Anti-UAV410 run, in order, on the Mac Studio. Waits until aerial-awareness's queue and
# training are finished, so it never competes with them for the GPU.
#   nohup zsh scripts/mac_queue.sh > ~/datasets/thermal-drone-tracker/_logs/queue.out 2>&1 &
set -u
D=$HOME/datasets/thermal-drone-tracker
PY=${PY:-"$HOME/Library/Mobile Documents/com~apple~CloudDocs/drone test /drone-detector/.venv-rfdetr/bin/python"}
A410=$D/raw/AntiUAV410; CST=$D/raw/CST-AntiUAV; NAME=a410_s10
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
  caffeinate -i "$PY" -m tdt.train --data $D/coco/$NAME --name $n "$@" >> $l 2>&1 &
  local pid=$!; prune_loop $D/runs/$n $pid &
  wait $pid
}
free_gb() { df -g $D | awk 'NR==2{print $4}'; }
cd "${0:A:h}/.." || exit 1
log "armed: waiting for aerial-awareness jobs to finish"
while pgrep -f "aerial\.(train_core|evaluate|persistence)|queue_thermal_v2|_tools/queue|supervise2|final_score" >/dev/null; do sleep 300; done
log "Mac is free"

[[ -f $D/coco/$NAME/stats.json ]] || { log "build COCO"; "$PY" -m tdt.to_coco --root $A410 --out $D/coco/$NAME >> $LOG 2>&1; }
log "1-epoch timing probe"   # measures real MPS speed before committing to the long run
train probe $D/_logs/probe.log --epochs 1
log "train $NAME"
train $NAME $D/_logs/train_$NAME.log --resume \
  || log "training exited non-zero, see train_$NAME.log"
W=$D/models/$NAME-rfdetr-large.pth
[[ -f $W ]] || { log "no model, stopping"; exit 1; }
for split in val test; do
  log "detect $split"; caffeinate -i "$PY" -m tdt.detect --root $A410 --split $split --weights $W --name $NAME >> $D/_logs/detect.log 2>&1
done
log "oracle yardstick on val"; "$PY" -m tdt.detect --root $A410 --split val --detector oracle --name oracle >> $D/_logs/detect.log 2>&1
log "tune on val"; "$PY" -m tdt.tune --root $A410 --cache $NAME --trials 400 --out configs/tracker_tuned.json >> $LOG 2>&1
git add configs/tracker_tuned.json && git commit -qm "Freeze tracker settings tuned on Anti-UAV410 val" || true
log "TEST, once"
"$PY" -m tdt.run --root $A410 --split test --cache $NAME --config configs/tracker_tuned.json \
  --att-dir $D/_toolkits/Anti-UAV410/annos/test/att >> $LOG 2>&1
zsh scripts/verify_official.sh results/$NAME/AntiUAV410/test/tracker_tuned test >> $LOG 2>&1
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
  log "CST zero-shot"; caffeinate -i "$PY" -m tdt.detect --root $CST --split test --weights $W --name $NAME >> $D/_logs/detect.log 2>&1
  "$PY" -m tdt.run --root $CST --split test --cache $NAME --config configs/tracker_tuned.json >> $LOG 2>&1
fi
log "QUEUE DONE"

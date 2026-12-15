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
cd "${0:A:h}/.." || exit 1
log "armed: waiting for aerial-awareness jobs to finish"
while pgrep -f "aerial\.(train_core|evaluate|persistence)|queue_thermal_v2|_tools/queue|supervise2|final_score" >/dev/null; do sleep 300; done
log "Mac is free"

[[ -f $D/coco/$NAME/stats.json ]] || { log "build COCO"; "$PY" -m tdt.to_coco --root $A410 --out $D/coco/$NAME >> $LOG 2>&1; }
log "1-epoch timing probe"   # measures real MPS speed before committing to the long run
caffeinate -i "$PY" -m tdt.train --data $D/coco/$NAME --name probe --epochs 1 >> $D/_logs/probe.log 2>&1
log "train $NAME"
caffeinate -i "$PY" -m tdt.train --data $D/coco/$NAME --name $NAME --resume >> $D/_logs/train_$NAME.log 2>&1 \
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
if [[ -d $CST/test ]]; then
  log "CST zero-shot"; caffeinate -i "$PY" -m tdt.detect --root $CST --split test --weights $W --name $NAME >> $D/_logs/detect.log 2>&1
  "$PY" -m tdt.run --root $CST --split test --cache $NAME --config configs/tracker_tuned.json >> $LOG 2>&1
fi
log "QUEUE DONE"

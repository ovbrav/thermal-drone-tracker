#!/bin/zsh
# Seeds 2 and 3 of the released detector recipe (a410_s10 + the 5-epoch low-LR fine-tune), each picked on
# val, tracker retuned on val only, then Anti-UAV410 test and CST test tracked once each and scored with the
# official toolkits. The released model and configs/tracker_tuned.json are not touched.
#   PY=<python with requirements.txt> SEEDS="2 3" zsh scripts/seed_runs.sh
# Resumable: finished steps (model file, tuned config, report.json) are skipped; training resumes.
set -u
D=${TDT_DATA:-$HOME/datasets/thermal-drone-tracker}
PY=${PY:?set PY to a Python with requirements.txt installed}; export PY
"$PY" -c "import rfdetr" 2>/dev/null || { print "$PY has no rfdetr" >&2; exit 1; }
A410=$D/raw/AntiUAV410; CST=$D/raw/CST-AntiUAV
SEEDS=${SEEDS:-2 3}
mkdir -p $D/_logs; LOG=$D/_logs/seeds.log
log() { print -r -- "$(date '+%F %T') $*" | tee -a $LOG; }
prune_loop() {  # keep the 2 newest full checkpoints while a run trains (best_*.pth untouched), as mac_queue.sh
  while kill -0 $2 2>/dev/null; do
    ls -t $1/checkpoint_[0-9]*.ckpt 2>/dev/null | tail -n +3 | while read -r f; do rm -f -- "$f"; done
    sleep 120
  done
}
train() {  # train <name> <args...>
  local n=$1; shift
  [[ -f $D/models/$n-rfdetr-large.pth && -f $D/runs/$n/.done ]] && { log "skip train $n (done)"; return 0; }
  log "train $n $*"
  caffeinate -i "$PY" -m tdt.train --data $D/coco/a410_s10 --name $n --resume "$@" >> $D/_logs/train_$n.log 2>&1 &
  local pid=$!; prune_loop $D/runs/$n $pid &
  wait $pid || { log "training $n exited non-zero, see train_$n.log"; return 1; }
  touch $D/runs/$n/.done
}
best_map() {
  "$PY" - $D/runs/$1 <<'PYEOF'
import csv, json, sys
from pathlib import Path
r = Path(sys.argv[1]); skip = json.loads((r / "training_config.json").read_text()).get("skip_best_epochs", 0) if (r / "training_config.json").exists() else 0
v = [float(x["val/ema_mAP_50_95"]) for x in csv.DictReader(open(r / "metrics.csv")) if x.get("val/ema_mAP_50_95") and int(x["epoch"]) >= (skip or 0)] if (r / "metrics.csv").exists() else []
print(max(v) if v else -1)
PYEOF
}
cd "${0:A:h}/.." || exit 1
for k in ${=SEEDS}; do
  N=a410_s10_seed$k
  train $N --seed $k || exit 1
  train ${N}_ft --seed $k --weights $D/runs/$N/checkpoint_best_ema.pth --lr 1e-5 --lr-encoder 1.5e-5 --epochs 5 --patience 5 --skip-best 0 || exit 1
  a=$(best_map ${N}_ft); b=$(best_map $N); USE=${N}_ft; (( b > a )) && USE=$N
  log "seed $k model pick on val: ${N}_ft $a vs $N $b -> $USE"
  print -r -- "$USE" > $D/runs/$N/picked.txt
  W=$D/models/$USE-rfdetr-large.pth
  for split in val test; do
    [[ $(ls $D/cache/$USE/AntiUAV410/$split 2>/dev/null | wc -l) -ge 1 ]] && [[ -f $D/cache/$USE/AntiUAV410/$split/.done ]] && continue
    log "seed $k detect A410 $split"
    caffeinate -i "$PY" -m tdt.detect --root $A410 --split $split --weights $W --name $USE >> $D/_logs/detect.log 2>&1 || exit 1
    touch $D/cache/$USE/AntiUAV410/$split/.done
  done
  CFG=configs/tracker_tuned_seed$k.json
  [[ -f $CFG ]] || { log "seed $k tune on val"; "$PY" -m tdt.tune --root $A410 --cache $USE --trials 400 --out $CFG >> $LOG 2>&1 || exit 1; }
  R=results/$USE/AntiUAV410/test/tracker_tuned_seed$k
  [[ -f $R/report.json ]] || { log "seed $k A410 TEST, once"; "$PY" -m tdt.run --root $A410 --split test --cache $USE --config $CFG \
      --att-dir $D/_toolkits/Anti-UAV410/annos/test/att >> $LOG 2>&1 || exit 1; }
  if [[ -d $CST/test ]]; then
    if [[ ! -f $D/cache/$USE/CST-AntiUAV/test/.done ]]; then
      log "seed $k detect CST test"
      caffeinate -i "$PY" -m tdt.detect --root $CST --split test --weights $W --name $USE >> $D/_logs/detect.log 2>&1 || exit 1
      touch $D/cache/$USE/CST-AntiUAV/test/.done
    fi
    RC=results/$USE/CST-AntiUAV/test/tracker_tuned_seed$k
    [[ -f $RC/report.json ]] || { log "seed $k CST TEST, once"; "$PY" -m tdt.run --root $CST --split test --cache $USE --config $CFG >> $LOG 2>&1 || exit 1; }
  fi
  log "seed $k done ($USE)"
done
"$PY" scripts/seed_summary.py --out results/seeds/seeds.json && log "SEEDS DONE"

#!/bin/zsh
# Fetch Anti-UAV410 + CST Anti-UAV (Google Drive mirrors, no Baidu needed) and the two official toolkits,
# and unpack them to $D/raw/AntiUAV410/{train,val,test} and $D/raw/CST-AntiUAV/{train,val,test}.
# The datasets can't be redistributed, so they always come from the authors' own links.
#   zsh scripts/download.sh            # both datasets
#   zsh scripts/download.sh a410       # Anti-UAV410 only
#   zsh scripts/download.sh cst        # CST Anti-UAV only
#   zsh scripts/download.sh baselines  # published trackers' result files (for re-scoring baselines)
# Disk: ~19 GB for Anti-UAV410 (zip + unpacked), ~46 GB peak for CST (parts + unpacked); set
# KEEP_ARCHIVES=0 to delete each archive once its unpacked files check out (then ~10 + ~24 GB).
set -eu
D=${TDT_DATA:-$HOME/datasets/thermal-drone-tracker}
PY=${PY:-python3}
KEEP_ARCHIVES=${KEEP_ARCHIVES:-1}
for tool in git unzip bsdtar; do
  command -v $tool >/dev/null || { print "missing: $tool (Ubuntu: sudo apt-get install git unzip libarchive-tools)" >&2; exit 1; }
done
mkdir -p $D/raw $D/_toolkits
what=${1:-all}
need_gdown() {  # uv-made venvs have no pip: fall back to uv pip.
  "$PY" -c "import gdown" 2>/dev/null || "$PY" -m pip -q install gdown 2>/dev/null || uv pip install -q --python "$PY" gdown
}

# Official toolkits: the attribute files (annos/<split>/att) and the reference scoring code live here.
[[ -d $D/_toolkits/Anti-UAV410 ]] || git clone --depth 1 https://github.com/HwangBo94/Anti-UAV410 $D/_toolkits/Anti-UAV410
[[ -d $D/_toolkits/CST-Anti-UAV ]] || git clone --depth 1 https://github.com/PCwenyue/CST-Anti-UAV $D/_toolkits/CST-Anti-UAV

if [[ $what == all || $what == a410 ]] && [[ ! -d $D/raw/AntiUAV410/test ]]; then
  # Anti-UAV410, one 8.7 GB archive. Google Drive id from the toolkit README (Baidu: pwd a410, same files).
  need_gdown
  [[ -f $D/raw/AntiUAV410.zip ]] || "$PY" -m gdown 1zsdazmKS3mHaEZWS2BnqbYHPEcIaH5WR -O $D/raw/AntiUAV410.zip
  # The zip holds train/ val/ test/ at its top level: unpack into AntiUAV410/.
  rm -rf $D/raw/_a410_tmp && mkdir -p $D/raw/_a410_tmp
  unzip -q $D/raw/AntiUAV410.zip -d $D/raw/_a410_tmp
  top=$D/raw/_a410_tmp; [[ -d $top/test ]] || top=$(dirname "$(find $D/raw/_a410_tmp -maxdepth 3 -type d -name test | head -1)")
  mkdir -p $D/raw/AntiUAV410 && mv $top/train $top/val $top/test $D/raw/AntiUAV410/ && rm -rf $D/raw/_a410_tmp
  for s in train val test; do print "Anti-UAV410 $s: $(ls $D/raw/AntiUAV410/$s | wc -l | tr -d ' ') videos"; done  # expect 200 / 90 / 120
  [[ $KEEP_ARCHIVES == 1 ]] || rm -f $D/raw/AntiUAV410.zip
fi

if [[ $what == all || $what == cst ]] && [[ ! -d $D/raw/CST-AntiUAV/test ]]; then
  # CST Anti-UAV: one split zip (2 GiB parts) spread over TWO Drive folders, not mirrors:
  # folder 1 has .z01-.z07, folder 2 has .z08-.z10 + the final .zip (central directory). Need both.
  # ~22 GB download, 23.5 GB / 246,131 files once unpacked. If Drive refuses (quota), download the two
  # folders in a browser into $D/raw/CST-AntiUAV/ and rerun.
  need_gdown
  C=$D/raw/CST-AntiUAV; mkdir -p $C
  [[ -f $C/CST-AntiUAV.z07 ]] || "$PY" -m gdown --folder 13DIRzt1pC2c4Dhyi6yFhHBeMFoKPQtxU -O $C
  [[ -f $C/CST-AntiUAV.zip ]] || "$PY" -m gdown --folder 132CBS47zNjQemhBXGKTEsHdTgwiGzMub -O $C
  # Stream the parts through bsdtar (built into macOS; libarchive-tools on Linux): no joined copy.
  T=$D/raw/_cst_tmp; rm -rf $T; mkdir -p $T
  ( cd $C && cat CST-AntiUAV.z[0-9][0-9] CST-AntiUAV.zip ) | bsdtar -xf - -C $T
  n=$(find $T -type f | wc -l | tr -d ' ')
  src=$(dirname "$(find $T -maxdepth 4 -type d -name test | head -1)")
  if (( n >= 246000 )) && [[ -d $src/test ]]; then
    mv $src/train $src/val $src/test $C/ && rm -rf $T
    for s in train val test; do print "CST Anti-UAV $s: $(ls $C/$s | wc -l | tr -d ' ') videos"; done  # expect 120 / 40 / 60
    [[ $KEEP_ARCHIVES == 1 ]] || rm -f $C/CST-AntiUAV.z[0-9][0-9] $C/CST-AntiUAV.zip
  else
    print "CST unpack incomplete ($n files, expected 246,131); parts kept, partial files in $T" >&2; exit 1
  fi
fi

if [[ $what == baselines ]]; then
  # Published trackers' raw result files, to re-score the baselines with the official code.
  need_gdown
  [[ -f $D/raw/a410_tracking_results.zip ]] || "$PY" -m gdown 1AlLpoMorj-7bKA1zqo1DkuEZ9h0jQs_- -O $D/raw/a410_tracking_results.zip
  # CST trackers' result files: see the CST toolkit README's download links (not automated here).
fi
du -sh $D/raw/* 2>/dev/null || true

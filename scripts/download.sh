#!/bin/zsh
# Fetch Anti-UAV410 + CST Anti-UAV (Google Drive mirrors, no Baidu needed) and the two official toolkits.
# Light on CPU: safe to run while another training job is going, but it does use disk and network.
#   zsh scripts/download.sh            # both datasets
#   zsh scripts/download.sh a410       # Anti-UAV410 only
set -eu
D=$HOME/datasets/thermal-drone-tracker
PY=${PY:-"$HOME/Library/Mobile Documents/com~apple~CloudDocs/drone test /drone-detector/.venv-rfdetr/bin/python"}
mkdir -p $D/raw $D/_toolkits
# uv-made venvs have no pip: fall back to uv pip.
"$PY" -c "import gdown" 2>/dev/null || "$PY" -m pip -q install gdown 2>/dev/null || uv pip install -q --python "$PY" gdown
what=${1:-all}

# Official toolkits: the attribute files (annos/<split>/att) and the reference scoring code live here.
[[ -d $D/_toolkits/Anti-UAV410 ]] || git clone --depth 1 https://github.com/HwangBo94/Anti-UAV410 $D/_toolkits/Anti-UAV410
[[ -d $D/_toolkits/CST-Anti-UAV ]] || git clone --depth 1 https://github.com/PCwenyue/CST-Anti-UAV $D/_toolkits/CST-Anti-UAV

if [[ $what == all || $what == a410 ]]; then
  # Anti-UAV410, one archive. Google Drive id from the toolkit README (Baidu: pwd a410, same files).
  [[ -f $D/raw/AntiUAV410.zip ]] || "$PY" -m gdown 1zsdazmKS3mHaEZWS2BnqbYHPEcIaH5WR -O $D/raw/AntiUAV410.zip
  [[ -d $D/raw/AntiUAV410/test ]] || { unzip -q $D/raw/AntiUAV410.zip -d $D/raw/ && ls $D/raw; }
fi
if [[ $what == all || $what == a410 ]]; then
  # Published trackers' raw result files (SiamDT included), so we can re-score the 67.69 ourselves.
  [[ -f $D/raw/a410_tracking_results.zip ]] || "$PY" -m gdown 1AlLpoMorj-7bKA1zqo1DkuEZ9h0jQs_- -O $D/raw/a410_tracking_results.zip
fi
if [[ $what == all || $what == cst ]]; then
  # CST Anti-UAV: one split zip (2 GiB parts) spread over TWO Drive folders, not mirrors:
  # folder 1 has .z01-.z07, folder 2 has .z08-.z10 + the final .zip (central directory). Need both.
  # ~22 GB download, 23.5 GB / 246k files once extracted (CST-AntiUAV/CST-AntiUAV/{train,val,test}).
  C=$D/raw/CST-AntiUAV; mkdir -p $C
  [[ -f $C/CST-AntiUAV.z07 ]] || "$PY" -m gdown --folder 13DIRzt1pC2c4Dhyi6yFhHBeMFoKPQtxU -O $C
  [[ -f $C/CST-AntiUAV.zip ]] || "$PY" -m gdown --folder 132CBS47zNjQemhBXGKTEsHdTgwiGzMub -O $C
  # Extraction is left manual (needs ~24 GB more free disk): join with `zip -s 0` or use 7-Zip.
files per folder;
  # if it stops early, download the folder in a browser instead (Baidu: pwd nayi).
  [[ -d $D/raw/CST-AntiUAV ]] || "$PY" -m gdown --folder 13DIRzt1pC2c4Dhyi6yFhHBeMFoKPQtxU -O $D/raw/CST-AntiUAV \
    || "$PY" -m gdown --folder 132CBS47zNjQemhBXGKTEsHdTgwiGzMub -O $D/raw/CST-AntiUAV
fi
du -sh $D/raw/* 2>/dev/null

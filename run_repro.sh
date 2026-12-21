#!/bin/bash
# Lecture 19 reproductions (master seed 25) and report Figure 1.
#   bash run_repro.sh            # all: Gaussian (CPU, seconds) + SD 1.5 sets (GPU, ~2.5 h) + figure
#   bash run_repro.sh gauss|sd|fig
# Outputs: runs/repro/{gauss_results.json, sd_results.json, fig1_gauss.png, fig3_pr.png, fig1_sd.png, sd_fid/A,B}
#          report/figs/fig_repro.{pdf,png}
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${PREFLOOP_ENV:-prefloop}"
cd "$ROOT"
mkdir -p runs/repro
FILTER='FutureWarning|UserWarning|deprecat|warnings.warn|^\s*$'
WHAT=${1:-all}
if [ "$WHAT" = gauss ] || [ "$WHAT" = all ]; then
  python -m repro.fig_gauss 2>&1 | grep --line-buffered -v -E "$FILTER"
fi
if [ "$WHAT" = sd ] || [ "$WHAT" = all ]; then
  if [ -n "$MAX_POWER_W" ]; then
    PL=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | cut -d. -f1)
    if [ "$PL" -gt "$MAX_POWER_W" ]; then echo "GPU power limit ${PL} W > ${MAX_POWER_W} W" >&2; exit 1; fi
  fi
  for step in gen feat curve; do
    python -m repro.fig1_sd $step 2>&1 | grep --line-buffered -v -E "$FILTER"
  done
fi
if [ "$WHAT" = fig ] || [ "$WHAT" = all ]; then
  python report/make_fig_repro.py
fi

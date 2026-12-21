#!/bin/bash
# Run one prefloop module in the `prefloop` conda env from the repository root.
#   bash run.sh adapt_loop --run runs/main --phase 0 --target 32
# Optional: MAX_POWER_W=200 refuses to start if the GPU power limit is above that value.
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${PREFLOOP_ENV:-prefloop}"
cd "$ROOT"
if [ -n "$MAX_POWER_W" ]; then
  PL=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | cut -d. -f1)
  if [ "$PL" -gt "$MAX_POWER_W" ]; then
    echo "GPU power limit is ${PL} W (> MAX_POWER_W=${MAX_POWER_W}); run 'nvidia-smi -pl ${MAX_POWER_W}' first." >&2
    exit 1
  fi
fi
MOD=$1; shift
mkdir -p runs
python -m prefloop.$MOD "$@" 2>&1 | grep --line-buffered -v -E "FutureWarning|UserWarning|deprecat|warnings.warn|^\s*$"

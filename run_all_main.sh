#!/bin/bash
# Main experiment end to end: SD 1.5 reference sets (if missing) -> 4 phases of the loop with LoRA rounds ->
# evaluation of ck0..ck4 -> report Figure 2 and Table 1.   About 8 GPU-hours on one RTX 3090.
#   bash run_all_main.sh [runs/main]
# Outputs: <run>/{phase*,buffer,lora/ck*,eval/report.txt}, report/figs/{fig_main.pdf,table_main.tex,stages.json}
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
RUN=${1:-runs/main}
bash run_repro.sh sd   # resumable (skips existing images); ck0 = SD set A and the P/R reference = set B
bash run_main.sh "$RUN"
bash run_eval.sh "$RUN"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"; conda activate "${PREFLOOP_ENV:-prefloop}"
python report/make_fig_main.py --run "$RUN"
echo "all finished $(date '+%F %T')"

#!/bin/bash
# Evaluate ck0..ck4 of a main run (needs runs/repro/sd_fid/A,B from run_repro.sh sd).   Usage: bash run_eval.sh runs/main
# Output: <run>/eval/report.{txt,json} and per-checkpoint samples / judge records.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
RUN=$1
echo "eval start $(date '+%F %T')"
for CK in ${CKS:-0 1 2 3 4}; do
  bash run.sh eval_ckpt gen   --run "$RUN" --ck $CK
  bash run.sh eval_ckpt judge --run "$RUN" --ck $CK
  bash run.sh eval_ckpt feats --run "$RUN" --ck $CK
  bash run.sh eval_ckpt held  --run "$RUN" --ck $CK
done
bash run.sh eval_ckpt report --run "$RUN"
echo "eval done $(date '+%F %T')"

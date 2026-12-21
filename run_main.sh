#!/bin/bash
# Main experiment, collection + adaptation: phase P (Judge-Edit loop, 32 accepted pairs) -> LoRA round P+1, P = 0..3.
# Each step is resumable (skips if already complete).   Usage: bash run_main.sh runs/main
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
RUN=${1:-runs/main}
mkdir -p "$RUN"
echo "run dir: $RUN  start $(date '+%F %T')"
for P in ${PHASES:-0 1 2 3}; do
  bash run.sh adapt_loop --run "$RUN" --phase $P --target 32 --prompts ${PROMPTS:-target}
  bash run.sh lora_train --run "$RUN" --round $((P+1)) --k 10
done
echo "all done at $(date '+%F %T')"

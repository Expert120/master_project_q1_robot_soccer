#!/usr/bin/env bash
# EMEN 7030: fill in missing kicking seeds in parallel (baseline s2, s3 and
# matched-lr1e-4 s3).  Safe to re-run: finished runs are skipped, interrupted
# ones resume, running ones are left alone.
#   bash scripts/emen7030/start_final_seeds.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
python -c "import torch, mujoco" 2>/dev/null || { echo "Activate env_q1 first."; exit 2; }
mkdir -p logs/emen7030
for run in ${RUNS:-baseline:7030102 baseline:7030103 matched-lr1e-4:7030103}; do
  config=${run%%:*}; seed=${run##*:}
  if [[ -f logs/emen7030/kick/$config/s$seed/DONE ]]; then echo "$config seed $seed: already finished"; continue; fi
  if pgrep -f "q1_soccer.train --config logs/emen7030/kick-configs/$config-s$seed.json" >/dev/null; then
    echo "$config seed $seed: already running"; continue
  fi
  CONFIGS=$config SEEDS=$seed nohup bash scripts/emen7030/run_kicking.sh \
    >> "logs/emen7030/run_kicking_$config-s$seed.log" 2>&1 &
  echo "$config seed $seed: started"
  sleep "${STAGGER:-30}"
done

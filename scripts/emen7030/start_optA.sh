#!/usr/bin/env bash
# EMEN 7030 option A: start optA and optA-boot005 (seed 7030101) in parallel,
# alongside whatever kicking queue is already running.
#   bash scripts/emen7030/start_optA.sh
# Logs: logs/emen7030/run_kicking_optA.log, run_kicking_optA-boot005.log
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
python -c "import torch, mujoco" 2>/dev/null || { echo "Activate env_q1 first."; exit 2; }
warm=logs/emen7030/kick/matched/s7030101/latest/last.pt
[[ -f $warm ]] || { echo "Missing $warm"; exit 2; }
mkdir -p logs/emen7030
for config in ${OPTA_CONFIGS:-optA optA-boot005}; do
  if pgrep -f "kick-configs/$config-s" >/dev/null; then
    echo "$config is already training; not starting it again."; continue
  fi
  CONFIGS=$config SEEDS=${OPTA_SEEDS:-7030101} nohup bash scripts/emen7030/run_kicking.sh \
    >> "logs/emen7030/run_kicking_$config.log" 2>&1 &
  echo "Started $config (log: logs/emen7030/run_kicking_$config.log)"
  sleep 30  # stagger GPU reservations
done

#!/usr/bin/env bash
# EMEN 7030: once the running kicking queue finishes, train more seeds.
#   bash scripts/emen7030/queue_kick_seeds.sh
# Defaults: matched-lr1e-3, matched-lr1e-4 and matched-lr1e-3-anchor5,
# seeds 7030102 7030103 (finished runs are skipped).
# Returns immediately; kick_seed_waiter.sh waits in the background.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
python -c "import torch, mujoco" 2>/dev/null || { echo "Activate env_q1 first."; exit 2; }
if pgrep -f "^bash scripts/emen7030/kick_seed_waiter\.sh" >/dev/null; then
  echo "A queued kicking job is already waiting."; exit 1
fi
export CONFIGS=${CONFIGS:-"matched-lr1e-3 matched-lr1e-4 matched-lr1e-3-anchor5"}
export SEEDS=${SEEDS:-"7030102 7030103"}
mkdir -p logs/emen7030
nohup bash scripts/emen7030/kick_seed_waiter.sh >> logs/emen7030/run_kicking.log 2>&1 &
sleep 2
echo "Queued kicking: $CONFIGS | seeds $SEEDS"
echo "It starts by itself when the current kicking runs finish."

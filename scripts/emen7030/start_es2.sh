#!/usr/bin/env bash
# EMEN 7030: ES round 2 (goal-focused) from the round-1 ES policy, in the background.
#   bash scripts/emen7030/start_es2.sh
# 12 s practice games, ball out of bounds penalised, larger goal bonus, progress
# rewarded up to 3 m.  New seed blocks: training 9.55M+, checks 9.65M+.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
python -c "import torch, mujoco" 2>/dev/null || { echo "Activate env_q1 first."; exit 2; }
init=logs/emen7030/es/es-main/best.pt
[[ -f $init ]] || { echo "Missing $init"; exit 2; }
if pgrep -f "q1_soccer.es_finetune" >/dev/null; then echo "ES is already running."; exit 0; fi
mkdir -p logs/emen7030/es
nohup python -m q1_soccer.es_finetune --init "$init" --output logs/emen7030/es/es-goal \
  --horizon-s 12 --out-penalty 1.5 --goal-bonus 3 --progress-cap 3 \
  --train-seed 9550000 --validation-seed 9650000 \
  --workers "${ES_WORKERS:-16}" --generations "${ES_GENERATIONS:-3000}" --hours "${ES_HOURS:-20}" \
  >> logs/emen7030/es/es-goal.log 2>&1 &
sleep 90
echo "ES round 2 started (log: logs/emen7030/es/es-goal.log). Latest lines:"
tail -n 3 logs/emen7030/es/es-goal.log | cut -c1-200

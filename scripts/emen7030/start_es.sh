#!/usr/bin/env bash
# EMEN 7030: start (or resume) the one ES gait-initiation attempt in the background.
#   bash scripts/emen7030/start_es.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
python -c "import torch, mujoco" 2>/dev/null || { echo "Activate env_q1 first."; exit 2; }
init=logs/emen7030/kick/matched-lr1e-4/s7030102/q1-robot-supermimic-20261130-223653/best.pt
[[ -f $init ]] || { echo "Missing $init"; exit 2; }
if pgrep -f "q1_soccer.es_finetune" >/dev/null; then echo "ES is already running."; exit 0; fi
mkdir -p logs/emen7030/es
nohup python -m q1_soccer.es_finetune --init "$init" --output logs/emen7030/es/es-main \
  --workers "${ES_WORKERS:-16}" --generations "${ES_GENERATIONS:-2000}" --hours "${ES_HOURS:-20}" \
  >> logs/emen7030/es/es-main.log 2>&1 &
sleep 60
echo "ES started (log: logs/emen7030/es/es-main.log). Latest lines:"
tail -n 3 logs/emen7030/es/es-main.log

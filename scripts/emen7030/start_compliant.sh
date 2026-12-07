#!/usr/bin/env bash
# EMEN7029: compliant kicking pipeline in the background.
#   bash scripts/emen7030/start_compliant.sh
# 1. q1_soccer.distill: random-init student, behaviour cloning on q1_bounded_v1 with
#    teacher labels, then DAgger rounds (teacher labels only).  Skipped when done.
# 2. q1_soccer.es_finetune from the student's best.pt (round-1 ES settings), until
#    COMPLIANT_ES_HOURS (default 16) or a restart.  Resumes after a shutdown.
# Logs: logs/emen7030/compliant.log
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
python -c "import torch, mujoco" 2>/dev/null || { echo "Activate env_q1 first."; exit 2; }
if pgrep -f "q1_soccer.(distill|es_finetune)" >/dev/null; then echo "Already running."; exit 0; fi
mkdir -p logs/emen7030
nohup bash -c '
  set -u
  out=logs/emen7030/distill/student
  if [[ ! -f $out/status.json ]]; then
    rm -rf "$out"   # distillation restarts from scratch if it was interrupted (about 1-2 h)
    python -m q1_soccer.distill --output "$out" --workers "${COMPLIANT_WORKERS:-16}" || exit 1
  fi
  python -m q1_soccer.es_finetune --init "$out/best.pt" --output logs/emen7030/es/es-student \
    --train-seed 9560000 --validation-seed 9660000 --workers "${COMPLIANT_WORKERS:-16}" \
    --generations 4000 --hours "${COMPLIANT_ES_HOURS:-16}"
' >> logs/emen7030/compliant.log 2>&1 &
sleep 30
echo "Compliant pipeline started (log: logs/emen7030/compliant.log)."
tail -n 3 logs/emen7030/compliant.log | cut -c1-200

#!/usr/bin/env bash
# EMEN 7030: run the kicking and pole-weaving plans one after the other.
#
#   mkdir -p logs/emen7030
#   nohup bash scripts/emen7030/run_everything.sh > logs/emen7030/run_everything.log 2>&1 &
#
# Each task keeps its own log (logs/emen7030/run_kicking.log, run_all.log) and
# both are safe to re-run: finished runs are skipped.
#
# Environment overrides:
#   TASKS         [kicking pole]   order matters; kicking first because it has
#                 headroom on the official evaluation, pole weaving does not
#   KICK_CONFIGS  passed to run_kicking.sh as CONFIGS [its default]
#   POLE_CONFIGS  passed to run_all.sh as CONFIGS     [its default]
#   SEEDS, DEVICE and the per-script variables pass through unchanged.

set -uo pipefail
TASKS=${TASKS:-"kicking pole"}
mkdir -p logs/emen7030
status=0
for task in $TASKS; do
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] starting $task"
  case $task in
    kicking) CONFIGS=${KICK_CONFIGS:-} bash scripts/emen7030/run_kicking.sh >> logs/emen7030/run_kicking.log 2>&1 ;;
    pole) CONFIGS=${POLE_CONFIGS:-} bash scripts/emen7030/run_all.sh >> logs/emen7030/run_all.log 2>&1 ;;
    *) echo "unknown task $task"; false ;;
  esac
  code=$?
  [[ $code -eq 0 ]] || status=1
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] finished $task (exit $code)"
done
python scripts/emen7030/summarize.py logs/emen7030/results || true
exit $status

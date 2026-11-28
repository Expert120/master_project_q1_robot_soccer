#!/usr/bin/env bash
# Started by queue_kick_seeds.sh: wait for the running kicking queue, then
# run run_kicking.sh with the CONFIGS / SEEDS passed in the environment.
cd "$(dirname "$0")/../.." || exit 2
while pgrep -f "^bash scripts/emen7030/run_kicking\.sh" >/dev/null; do sleep "${WAIT_SECONDS:-300}"; done
echo "[$(date '+%Y-%m-%d %H:%M:%S')] queued kicking starting: $CONFIGS | seeds $SEEDS"
exec bash scripts/emen7030/run_kicking.sh

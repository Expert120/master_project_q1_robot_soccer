#!/usr/bin/env bash
# EMEN 7030 phase 2: kicking step-size test + reduced pole plan.
#
# Run from the repository root with the env_q1 environment active:
#   bash scripts/emen7030/start_phase2.sh            # kicking and pole in parallel
#   PARALLEL=0 bash scripts/emen7030/start_phase2.sh # pole only after kicking
#
# Kicking: matched-lr1e-3 then matched-lr1e-4, seed 7030101, warm-started from
# the world model of the finished matched run (policy updates begin after
# ~100 iterations instead of ~5000).  Pole: baseline, full, clearance-unfreeze
# x 3 seeds, seed-major.  Re-running is safe: finished runs are skipped and an
# interrupted one resumes.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
python -c "import torch, mujoco" 2>/dev/null || { echo "Activate env_q1 first."; exit 2; }
warm=logs/emen7030/kick/matched/s7030101/latest/last.pt
[[ -f $warm ]] || { echo "Missing $warm (finished matched run needed)."; exit 2; }
if pgrep -f "scripts/emen7030/run_(everything|all|kicking)\.sh" >/dev/null; then
  echo "EMEN 7030 training is already running:"; pgrep -af "scripts/emen7030/run_"; exit 1
fi
mkdir -p logs/emen7030
KICK_CONFIGS=${KICK_CONFIGS:-"matched-lr1e-3 matched-lr1e-4"}
KICK_SEEDS=${KICK_SEEDS:-"7030101"}
POLE_CONFIGS=${POLE_CONFIGS:-"baseline full clearance-unfreeze"}
POLE_SEEDS=${POLE_SEEDS:-"7030101 7030102 7030103"}
kick="CONFIGS='$KICK_CONFIGS' SEEDS='$KICK_SEEDS' bash scripts/emen7030/run_kicking.sh >> logs/emen7030/run_kicking.log 2>&1"
pole="CONFIGS='$POLE_CONFIGS' SEEDS='$POLE_SEEDS' bash scripts/emen7030/run_all.sh >> logs/emen7030/run_all.log 2>&1"
if [[ ${PARALLEL:-1} == 1 ]]; then
  nohup bash -c "$kick" >/dev/null 2>&1 &
  sleep 60  # let kicking reserve its GPU budget before pole starts
  nohup bash -c "$pole" >/dev/null 2>&1 &
  echo "Started kicking and pole weaving in parallel."
else
  nohup bash -c "$kick; $pole" >/dev/null 2>&1 &
  echo "Started kicking, then pole weaving."
fi
sleep 5
echo "Kicking: $KICK_CONFIGS (seeds $KICK_SEEDS)"
echo "Pole:    $POLE_CONFIGS (seeds $POLE_SEEDS)"
echo "Check:   tail -3 logs/emen7030/run_kicking.log; tail -3 logs/emen7030/run_all.log; nvidia-smi"

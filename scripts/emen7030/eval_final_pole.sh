#!/usr/bin/env bash
# EMEN 7030: evaluate the FINAL trained checkpoint (latest.pt, update 2500) of
# every finished pole run.  best.pt is selected by tracking RMSE and for 5 of 9
# runs is the update-25 checkpoint, i.e. the untouched warmup actor.
#
#   bash scripts/emen7030/eval_final_pole.sh      (puts itself in the background)
#
# Writes logs/emen7030/results-final/<config>-s<seed>-{course,stress,acceptance}.json
# and runs summarize.py there.  Safe to re-run; finished files are skipped.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
python -c "import torch, mujoco" 2>/dev/null || { echo "Activate env_q1 first."; exit 2; }
if [[ -z ${EMEN7030_BACKGROUND:-} ]]; then
  mkdir -p logs/emen7030
  EMEN7030_BACKGROUND=1 nohup bash "$0" >> logs/emen7030/eval_final.log 2>&1 &
  echo "Final-checkpoint pole evaluation started in the background."
  echo "Progress: tail -3 logs/emen7030/eval_final.log"
  exit 0
fi
ROOT=logs/emen7030
OUT=$ROOT/results-final
TRIALS=${TRIALS:-10}
WORKERS=${STRESS_WORKERS:-4}
mkdir -p "$OUT"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
for marker in $(ls $ROOT/{baseline,clearance,unfreeze,clearance-unfreeze,full}/s*/DONE 2>/dev/null); do
  config=$(basename "$(dirname "$(dirname "$marker")")"); seed=$(basename "$(dirname "$marker")")
  tag="$config-$seed"; checkpoint="$(cat "$marker")/latest.pt"
  [[ -f $checkpoint ]] || { log "$tag: no latest.pt"; continue; }
  if [[ ! -s $OUT/$tag-course.json ]]; then
    log "$tag: course evaluation (final checkpoint)"
    python -m course_evaluation --task pole-weaving --checkpoint "$checkpoint" --device cpu \
      --output "$OUT/$tag-course.json" > "$OUT/$tag-course.log" 2>&1 || log "$tag: COURSE FAILED"
  fi
  if [[ ! -s $OUT/$tag-stress.json ]]; then
    log "$tag: stress test (final checkpoint)"
    python -m pole_task.stress --checkpoint "$checkpoint" --device cpu --trials "$TRIALS" \
      --workers "$WORKERS" --output "$OUT/$tag-stress.json" > "$OUT/$tag-stress.log" 2>&1 || log "$tag: STRESS FAILED"
  fi
  if [[ ! -s $OUT/$tag-acceptance.json ]]; then
    log "$tag: acceptance (final checkpoint)"
    python -m pole_task.acceptance --checkpoint "$checkpoint" --device cpu > "$OUT/$tag-acceptance.log" 2>&1
    python - "$OUT/$tag-acceptance.log" "$OUT/$tag-acceptance.json" <<'PY' || log "$tag: ACCEPTANCE FAILED"
import json, sys
text = open(sys.argv[1]).read()
start = text.find("{")
if start < 0:
    sys.exit(1)
json.dump(json.loads(text[start:]), open(sys.argv[2], "w"), indent=2)
PY
  fi
done
python scripts/emen7030/summarize.py "$OUT" && log "summary: $OUT"
log "final-checkpoint evaluation done"

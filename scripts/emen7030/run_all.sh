#!/usr/bin/env bash
# EMEN 7030: train every pole-weaving config x seed, then evaluate each result.
#
# Run from the repository root inside the env_q1 environment:
#
#   mkdir -p logs/emen7030
#   nohup bash scripts/emen7030/run_all.sh > logs/emen7030/run_all.log 2>&1 &
#   tail -f logs/emen7030/run_all.log
#
# Safe to re-run: finished runs are skipped, an interrupted run resumes from
# its latest.pt.  Everything lands under logs/emen7030/:
#   configs/<config>-s<seed>.json      generated config (seed + output dir)
#   <config>/s<seed>/run-*/            training run (best.pt, latest.pt, metrics)
#   results/<config>-s<seed>-acceptance.json
#   results/<config>-s<seed>-course.{json,csv}  official 40-episode course_evaluation
#   results/<config>-s<seed>-stress.json
#   results/summary.csv                one row per run x stress condition x course
#   results/course.csv                 one row per run: official success, progress, score
#
# Environment overrides (defaults in brackets):
#   CONFIGS        [baseline clearance unfreeze clearance-unfreeze full]
#   SEEDS          [7030101 7030102 7030103]  training seeds; kept apart from the
#                  public evaluation seeds 20261103-20261142
#   DEVICE         [config default, cuda:0]   e.g. DEVICE=cpu for a dry run
#   MAX_UPDATES    [full recipe, 2500]        e.g. 1 for a dry run
#   TRIALS         [10]  stress seeds per condition and course
#   STRESS_WORKERS [number of CPU cores, at most 8]
#   STRESS_CONDITIONS [all]                   e.g. "nominal dr+noise+push1.5"

set -uo pipefail

CONFIGS=${CONFIGS:-"baseline clearance unfreeze clearance-unfreeze full"}
SEEDS=${SEEDS:-"7030101 7030102 7030103"}
TRIALS=${TRIALS:-10}
STRESS_WORKERS=${STRESS_WORKERS:-$(( $(nproc) < 8 ? $(nproc) : 8 ))}
ROOT=logs/emen7030
POLE=courses/pole-weaving/pole_task

if [[ ! -f setup.py || ! -d $POLE ]]; then
  echo "Run this from the repository root." >&2; exit 2
fi
mkdir -p "$ROOT/configs" "$ROOT/results"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(stamp)] $*"; }

source_config() {  # baseline -> config.json, others -> configs/<name>.json
  if [[ $1 == baseline ]]; then echo "$POLE/config.json"; else echo "$POLE/configs/$1.json"; fi
}

make_config() {  # <name> <seed> -> path of generated config
  local out="$ROOT/configs/$1-s$2.json"
  python - "$(source_config "$1")" "$out" "$2" "$ROOT/$1/s$2" <<'PY'
import json, sys
source, out, seed, output_root = sys.argv[1:]
config = json.load(open(source))
config["seed"] = int(seed)
config["output_root"] = output_root
json.dump(config, open(out, "w"), indent=2)
PY
  echo "$out"
}

device_args=(); [[ -n ${DEVICE:-} ]] && device_args=(--device "$DEVICE")
update_args=(); [[ -n ${MAX_UPDATES:-} ]] && update_args=(--max-updates "$MAX_UPDATES")
condition_args=(); [[ -n ${STRESS_CONDITIONS:-} ]] && condition_args=(--conditions $STRESS_CONDITIONS)

log "configs: $CONFIGS | seeds: $SEEDS | device: ${DEVICE:-config default} | updates: ${MAX_UPDATES:-full}"
python -m pole_task.training --preflight-only --config "$POLE/config.json" > "$ROOT/preflight.json" \
  || { log "Preflight failed; see $ROOT/preflight.json"; exit 1; }

failures=0
# seed-major: every config finishes seed 1 before any starts seed 2, so a
# first complete comparison is available early
for seed in $SEEDS; do
  for name in $CONFIGS; do
    tag="$name-s$seed"
    config=$(make_config "$name" "$seed")
    done_marker="$ROOT/$name/s$seed/DONE"
    if [[ -f $done_marker ]]; then
      log "$tag: already trained ($(cat "$done_marker")), skipping training"
    else
      resume=()
      latest=$(ls -t "$ROOT/$name/s$seed"/run-*/latest.pt 2>/dev/null | head -1)
      [[ -n $latest ]] && resume=(--resume-checkpoint "$latest") && log "$tag: resuming from $latest"
      log "$tag: training"
      if python -m pole_task.training --config "$config" "${device_args[@]}" "${update_args[@]}" "${resume[@]}" \
           > "$ROOT/results/$tag-train.log" 2>&1; then
        run_dir=$(grep -E "^/.+/run-[0-9]{8}-[0-9]{6}(-[0-9]+)?$" "$ROOT/results/$tag-train.log" | tail -1)
        if [[ -z $run_dir || ! -d $run_dir ]]; then
          log "$tag: training exited 0 but printed no run directory"; failures=$((failures + 1)); continue
        fi
        echo "$run_dir" > "$done_marker"
        log "$tag: trained -> $run_dir"
      else
        log "$tag: TRAINING FAILED, see $ROOT/results/$tag-train.log"
        failures=$((failures + 1)); continue
      fi
    fi
    run_dir=$(cat "$done_marker")
    checkpoint="$run_dir/best.pt"; [[ -f $checkpoint ]] || checkpoint="$run_dir/latest.pt"

    if [[ ! -s $ROOT/results/$tag-acceptance.json ]]; then
      log "$tag: acceptance"
      python -m pole_task.acceptance --checkpoint "$checkpoint" --device cpu \
        > "$ROOT/results/$tag-acceptance.log" 2>&1
      # acceptance exits 1 when the policy fails; that is a result, not an error
      python - "$ROOT/results/$tag-acceptance.log" "$ROOT/results/$tag-acceptance.json" <<'PY'
import json, sys
text = open(sys.argv[1]).read()
start = text.find("{")
if start < 0:
    sys.exit("no acceptance JSON in log")
json.dump(json.loads(text[start:]), open(sys.argv[2], "w"), indent=2)
PY
      [[ $? -eq 0 ]] || { log "$tag: ACCEPTANCE FAILED TO RUN"; failures=$((failures + 1)); }
    fi
    if [[ ! -s $ROOT/results/$tag-course.json ]]; then
      log "$tag: course evaluation (40 episodes)"
      python -m course_evaluation --task pole-weaving --checkpoint "$checkpoint" --device cpu \
        --output "$ROOT/results/$tag-course.json" > "$ROOT/results/$tag-course.log" 2>&1 \
        || { log "$tag: COURSE EVALUATION FAILED, see $ROOT/results/$tag-course.log"; failures=$((failures + 1)); }
    fi
    if [[ ! -s $ROOT/results/$tag-stress.json ]]; then
      log "$tag: stress test ($TRIALS trials, $STRESS_WORKERS workers)"
      python -m pole_task.stress --checkpoint "$checkpoint" --device cpu --trials "$TRIALS" \
        --workers "$STRESS_WORKERS" "${condition_args[@]}" --output "$ROOT/results/$tag-stress.json" \
        > "$ROOT/results/$tag-stress.log" 2>&1 \
        || { log "$tag: STRESS FAILED, see $ROOT/results/$tag-stress.log"; failures=$((failures + 1)); }
    fi
  done
done

python scripts/emen7030/summarize.py "$ROOT/results" && log "summary: $ROOT/results/summary.csv"
log "finished with $failures failure(s)"
exit $(( failures > 0 ))

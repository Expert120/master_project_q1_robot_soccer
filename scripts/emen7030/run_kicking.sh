#!/usr/bin/env bash
# EMEN 7030: train every soccer-kicking config x seed, then run the official
# 40-episode course evaluation on each result.
#
# Run from the repository root inside the env_q1 environment:
#
#   mkdir -p logs/emen7030
#   nohup bash scripts/emen7030/run_kicking.sh > logs/emen7030/run_kicking.log 2>&1 &
#   tail -f logs/emen7030/run_kicking.log
#
# Safe to re-run: finished runs are skipped, an interrupted run resumes from
# its last.pt (q1_soccer.train always writes a fresh run directory).
# Everything lands under logs/emen7030/:
#   kick-configs/<config>-s<seed>.json         generated config
#   kick/<config>/s<seed>/q1-robot-supermimic-*/  training run(s)
#   results/kick-<config>-s<seed>-train.log
#   results/kick-<config>-s<seed>-course.{json,csv}  official evaluation
#   results/course.csv                         one row per run (both tasks)
#
# Environment overrides (defaults in brackets):
#   CONFIGS     [baseline matched matched-val]  baseline = configs/soccer.json,
#               others = courses/football-kicking/configs/emen7030/<name>.json:
#                 matched      validation + online data from course-style starts
#                 matched-val  ablation: course-style validation starts only
#                 no-online    ablation: registered starts, no online data
#   SEEDS       [7030101 7030102 7030103]
#   ITERATIONS  [config, 10000]   e.g. 20 for a timing run
#   GPU_GB      [config, 8]       training VRAM budget; the trainer also keeps
#               GPU_RESERVE_GB [config, 4] free for other jobs.  Lower both on a
#               small GPU, e.g. GPU_GB=6 GPU_RESERVE_GB=1
#   DEVICE      [config, cuda:0]

set -uo pipefail

CONFIGS=${CONFIGS:-"baseline matched matched-val"}
SEEDS=${SEEDS:-"7030101 7030102 7030103"}
ROOT=logs/emen7030
KICK=courses/football-kicking/configs

if [[ ! -f setup.py || ! -d $KICK ]]; then
  echo "Run this from the repository root." >&2; exit 2
fi
mkdir -p "$ROOT/kick-configs" "$ROOT/results"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(stamp)] $*"; }

source_config() {
  if [[ $1 == baseline ]]; then echo "$KICK/soccer.json"; else echo "$KICK/emen7030/$1.json"; fi
}

make_config() {  # <name> <seed> -> path of generated config
  local out="$ROOT/kick-configs/$1-s$2.json"
  python - "$(source_config "$1")" "$out" "$2" "$ROOT/kick/$1/s$2/auto" <<'PY' || return 1
import json, os, sys
source, out, seed, output = sys.argv[1:]
config = json.load(open(source))
config.pop("_comment", None)
config["seed"] = int(seed)
config["output"] = output
config["wandb"] = False  # no account needed; metrics.jsonl keeps the curves
for env, key, cast in (
    ("ITERATIONS", "iterations", int),
    ("GPU_GB", "gpu_memory_gb", float),
    ("GPU_RESERVE_GB", "gpu_reserve_gb", float),
    ("DEVICE", "device", str),
):
    if os.environ.get(env):
        config[key] = cast(os.environ[env])
json.dump(config, open(out, "w"), indent=2)
PY
  echo "$out"
}

run_status() {  # <run dir> -> completed / stopped / running / missing
  python - "$1/status.json" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1])).get("status", "missing"))
except Exception:
    print("missing")
PY
}

log "kicking | configs: $CONFIGS | seeds: $SEEDS | iterations: ${ITERATIONS:-config}"
failures=0
# seed-major: every config finishes seed 1 before any starts seed 2, so a
# first complete comparison is available early
for seed in $SEEDS; do
  for name in $CONFIGS; do
    tag="kick-$name-s$seed"
    base="$ROOT/kick/$name/s$seed"
    done_marker="$base/DONE"
    if [[ ! -f $(source_config "$name") ]]; then
      log "$tag: no config $(source_config "$name")"; failures=$((failures + 1)); continue
    fi
    config=$(make_config "$name" "$seed") || { log "$tag: CONFIG FAILED"; failures=$((failures + 1)); continue; }
    if [[ -f $done_marker ]]; then
      log "$tag: already trained ($(cat "$done_marker")), skipping training"
    else
      mkdir -p "$base"
      resume=()
      previous=$(ls -td "$base"/q1-robot-supermimic-* 2>/dev/null | head -1)
      [[ -n $previous && -f $previous/last.pt ]] && resume=(--resume "$previous/last.pt") \
        && log "$tag: resuming from $previous/last.pt"
      log "$tag: training"
      python -m q1_soccer.train --config "$config" "${resume[@]}" >> "$ROOT/results/$tag-train.log" 2>&1
      code=$?
      run_dir=$(ls -td "$base"/q1-robot-supermimic-* 2>/dev/null | head -1)
      status=$([[ -n $run_dir ]] && run_status "$run_dir" || echo missing)
      if [[ $code -ne 0 || $status != completed ]]; then
        log "$tag: TRAINING DID NOT COMPLETE (exit $code, status $status), see $ROOT/results/$tag-train.log"
        failures=$((failures + 1)); continue
      fi
      echo "$run_dir" > "$done_marker"
      log "$tag: trained -> $run_dir"
    fi
    run_dir=$(cat "$done_marker")
    checkpoint="$run_dir/best.pt"; [[ -f $checkpoint ]] || checkpoint="$run_dir/last.pt"

    if [[ ! -s $ROOT/results/$tag-course.json ]]; then
      log "$tag: course evaluation (40 episodes)"
      python -m course_evaluation --task kicking --checkpoint "$checkpoint" \
        --output "$ROOT/results/$tag-course.json" > "$ROOT/results/$tag-course.log" 2>&1 \
        || { log "$tag: COURSE EVALUATION FAILED, see $ROOT/results/$tag-course.log"; failures=$((failures + 1)); }
    fi
  done
done

python scripts/emen7030/summarize.py "$ROOT/results" && log "summary: $ROOT/results/course.csv"
log "kicking finished with $failures failure(s)"
exit $(( failures > 0 ))

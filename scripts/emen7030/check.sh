#!/usr/bin/env bash
# EMEN 7030: one-shot progress check.   bash scripts/emen7030/check.sh
cd "$(dirname "$0")/../.." || exit 2
echo "=== $(date)   up since $(uptime -s)"
echo; echo "=== kicking (last 5 lines)"; tail -5 logs/emen7030/run_kicking.log 2>/dev/null || echo "no kicking log"
echo; echo "=== pole weaving (last 5 lines)"; tail -5 logs/emen7030/run_all.log 2>/dev/null || echo "no pole log"
echo; echo "=== running EMEN 7030 jobs"
jobs=$(pgrep -af "scripts/emen7030/run_(all|kicking|everything)\.sh")
if [[ -n $jobs ]]; then echo "$jobs" | sed 's/^/  /'; else echo "  NONE - training is not running"; fi
echo; echo "=== GPU"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
nvidia-smi | grep -i python || echo "  no python process on the GPU"
for config in $(ls logs/emen7030/kick 2>/dev/null); do
  case $config in matched-lr*) echo; python3 scripts/emen7030/kick_diagnostics.py "$config";; esac
done
if ls logs/emen7030/results/*-course.json >/dev/null 2>&1; then
  echo; echo "=== official 40-episode scores"
  for f in logs/emen7030/results/*-course.json; do
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); o=d["overall"]; print("  %-40s success %.3f  progress %.3f  score %.2f" % (sys.argv[1].split("/")[-1][:-12], o["success_rate"], o["mean_progress"], d["task_score_out_of_15"]))' "$f"
  done
fi

#!/usr/bin/env bash
# EMEN 7030: set up a fresh Linux / WSL machine and start the full training plan.
#
# On the workstation, in a terminal (no clone needed first):
#
#   curl -fsSL https://raw.githubusercontent.com/Expert120/master_project_q1_robot_soccer/emen7030-robust-pole-weaving/scripts/emen7030/setup_workstation.sh -o setup.sh
#   bash setup.sh
#
# It installs Miniconda (conda-forge only, no Anaconda ToS needed), clones the
# repo with its submodule, builds the env_q1 environment, downloads the warmup
# checkpoint, runs the preflight and starts scripts/emen7030/run_all.sh in the
# background.  Safe to re-run: every finished step is skipped.
#
# Options (environment variables):
#   START=0             set up only, do not start training
#   CONFIGS / SEEDS     passed through to run_all.sh (default: full plan)
#   DIR                 checkout location [~/master_project_q1_robot_soccer]

set -eo pipefail  # no -u: conda activation scripts read unset variables

REPO_URL=https://github.com/Expert120/master_project_q1_robot_soccer.git
BRANCH=emen7030-robust-pole-weaving
DIR=${DIR:-$HOME/master_project_q1_robot_soccer}
CONDA_DIR=$HOME/miniconda3
ENV_NAME=env_q1
WARMUP_ID=1PmM1NoD09gKIwzqlj3-rCeQRdffVutjJ
WARMUP=courses/pole-weaving/pole_task/assets/checkpoints/warmup-checkpoint_2000.pt
START=${START:-1}

step() { echo; echo "=== [$(date '+%H:%M:%S')] $* ==="; }
fail() { echo; echo "SETUP STOPPED: $*" >&2; exit 1; }
retry() {  # retry <tries> <command...>
  local tries=$1 n=1; shift
  until "$@"; do
    (( n >= tries )) && return 1
    echo "  ...failed (attempt $n of $tries), retrying in 10 s"; n=$((n + 1)); sleep 10
  done
}
download() {  # download <url> <file>
  if command -v curl >/dev/null; then curl -fL --retry 3 -o "$2" "$1"
  else wget -O "$2" "$1"; fi
}

step "1/7 Checking the GPU"
if command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; then
  :
else
  echo "WARNING: nvidia-smi not found or failed. Training needs an NVIDIA GPU driver."
fi
echo "Free disk in $HOME: $(df -h "$HOME" | awk 'NR==2 {print $4}') (about 10 GB needed)"

step "2/7 Miniconda"
if [[ ! -x $CONDA_DIR/bin/conda ]]; then
  download https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh "$HOME/miniconda.sh"
  bash "$HOME/miniconda.sh" -b -p "$CONDA_DIR"
  rm -f "$HOME/miniconda.sh"
  "$CONDA_DIR/bin/conda" init bash >/dev/null
  echo "Installed Miniconda in $CONDA_DIR"
else
  echo "Already installed in $CONDA_DIR"
fi
# shellcheck disable=SC1091
source "$CONDA_DIR/etc/profile.d/conda.sh"
conda activate base
if ! command -v git >/dev/null; then
  echo "git not found; installing it from conda-forge"
  conda install -y --override-channels -c conda-forge git
fi

step "3/7 Project code ($DIR)"
if [[ ! -d $DIR/.git ]]; then
  retry 3 git clone -b "$BRANCH" "$REPO_URL" "$DIR"
else
  git -C "$DIR" fetch origin "$BRANCH" && git -C "$DIR" checkout "$BRANCH" \
    && git -C "$DIR" pull --ff-only origin "$BRANCH" \
    || echo "WARNING: could not update the existing checkout; using it as is"
fi
cd "$DIR"
submodule_ok() { [[ -f 3rdparty/SuperMimic/pyproject.toml ]]; }
if ! submodule_ok; then
  fetch_submodule() {
    git submodule update --init --recursive --depth 1 --progress && return 0
    rm -rf 3rdparty/SuperMimic .git/modules/3rdparty/SuperMimic
    return 1
  }
  retry 3 fetch_submodule || fail "the SuperMimic submodule did not download. Check the internet connection and re-run."
fi
submodule_ok || fail "3rdparty/SuperMimic is incomplete. Re-run this script."
echo "Code and submodule ready"

step "4/7 Python environment $ENV_NAME (first time: 10-30 min, PyTorch is ~3 GB)"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" --override-channels -c conda-forge python=3.11 pip
fi
conda activate "$ENV_NAME"
retry 3 pip install -r requirements.txt
pip install --no-deps -e .
pip install gdown scipy

step "5/7 CUDA check"
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
  || fail "PyTorch cannot see the GPU. This PyTorch build (CUDA 12.8) needs NVIDIA driver 570 or newer; the driver version is printed in step 1."

step "6/7 Warmup checkpoint"
if [[ ! -s $WARMUP ]]; then
  mkdir -p "$(dirname "$WARMUP")"
  retry 3 gdown "$WARMUP_ID" --output "$(dirname "$WARMUP")/"
fi
[[ -s $WARMUP ]] || fail "warmup checkpoint missing after download: $WARMUP"
echo "Found $WARMUP"

step "7/7 Preflight"
mkdir -p logs/emen7030
python -m pole_task.training --preflight-only --config courses/pole-weaving/pole_task/config.json \
  > logs/emen7030/setup-preflight.json || true
verdict=$(python - logs/emen7030/setup-preflight.json <<'PY'
import json, sys
try:
    report = json.load(open(sys.argv[1]))
except Exception as exc:
    print(f"broken preflight output ({exc})"); sys.exit()
if report.get("preflight") == "failed":
    print("failed: " + report.get("error", "")); sys.exit()
if not report.get("training_ready") or not report.get("initialization", {}).get("available"):
    print("failed: " + str(report.get("training_blocker") or "initialization unavailable")); sys.exit()
hardware = report.get("hardware", {})
print("ok" if hardware.get("ready") else "gpu-gate: " + json.dumps(hardware, sort_keys=True))
PY
)
case $verdict in
  ok) echo "Preflight passed"; DEVICE=${DEVICE:-} ;;
  gpu-gate*) echo "Preflight passed except the GPU memory check; training will use DEVICE=cuda:0"
             echo "  ${verdict#gpu-gate: }"; DEVICE=${DEVICE:-cuda:0} ;;
  *) fail "preflight $verdict (full output: $DIR/logs/emen7030/setup-preflight.json)" ;;
esac

echo
echo "Setup complete."
if [[ $START != 1 ]]; then
  echo "START=0, so training was not started. To start it:"
  echo "  cd $DIR && conda activate $ENV_NAME"
  echo "  ${DEVICE:+DEVICE=$DEVICE }nohup bash scripts/emen7030/run_all.sh > logs/emen7030/run_all.log 2>&1 &"
  exit 0
fi
if pgrep -f "scripts/emen7030/run_all.sh" >/dev/null; then
  echo "Training is already running; not starting a second copy."
else
  DEVICE=$DEVICE nohup bash scripts/emen7030/run_all.sh > logs/emen7030/run_all.log 2>&1 &
  sleep 5
  echo "Training started in the background (process $!)."
fi
cat <<EOF

Check progress any time (new terminal):
  cd $DIR
  tail -5 logs/emen7030/run_all.log
  nvidia-smi

Lock the screen when you leave; do not log out or shut down.
If training is ever stopped, just run this script again: finished runs are
skipped and the interrupted one resumes.
EOF

#!/usr/bin/env bash
# EMEN 7030: set up a fresh Linux / WSL machine and start the full training plan.
#
# On the workstation, in a terminal (no clone needed first):
#
#   curl -fsSL https://raw.githubusercontent.com/Expert120/master_project_q1_robot_soccer/emen7030-robust-pole-weaving/scripts/emen7030/setup_workstation.sh -o setup.sh
#   bash setup.sh
#
# It installs Miniconda (conda-forge only, no Anaconda ToS needed), clones the
# repo with its submodule, builds the env_q1 environment, downloads the pole
# warmup checkpoint plus the soccer expert checkpoint and dataset, runs the
# preflight and starts scripts/emen7030/run_everything.sh in the background
# (kicking plan, then pole-weaving plan).  Safe to re-run: finished steps and
# finished training runs are skipped.
#
# Options (environment variables):
#   START=0             set up only, do not start training
#   TASKS               [kicking pole]  e.g. TASKS=pole for pole weaving only
#   KICK_CONFIGS / POLE_CONFIGS / SEEDS   passed through (default: full plans)
#   WORKDIR             private folder for a shared account: the checkout,
#                       Miniconda and the environment all go inside it, and
#                       the shared ~/.bashrc is not modified
#   DIR                 checkout location [~/master_project_q1_robot_soccer]
#   ENV_NAME            conda environment name [env_q1]; use a unique name on a
#                       shared account so other users' environments are untouched

set -eo pipefail  # no -u: conda activation scripts read unset variables

REPO_URL=https://github.com/Expert120/master_project_q1_robot_soccer.git
BRANCH=emen7030-robust-pole-weaving
if [[ -n ${WORKDIR:-} ]]; then
  mkdir -p "$WORKDIR"; WORKDIR=$(cd "$WORKDIR" && pwd)
  DIR=${DIR:-$WORKDIR/master_project_q1_robot_soccer}
  CONDA_DIR=$WORKDIR/miniconda3
  CONDA_INIT=0
else
  DIR=${DIR:-$HOME/master_project_q1_robot_soccer}
  CONDA_DIR=$HOME/miniconda3
  CONDA_INIT=1
fi
ENV_NAME=${ENV_NAME:-env_q1}
WARMUP_ID=1PmM1NoD09gKIwzqlj3-rCeQRdffVutjJ
WARMUP=courses/pole-weaving/pole_task/assets/checkpoints/warmup-checkpoint_2000.pt
EXPERT_ID=1Hb_vHlk4TK_Y8A7NvUUSi5kduLvhXu7P
EXPERT=shared/supermimic/expert/checkpoints/model_17800.pth
EXPERT_SHA256=66faa8a2e8c9f4064477d5cb422bb14265996343e462ee4424a648de6ce9d65e
DATASET_ID=1xXA0tVHArtm6PNfAGGOxRq9V7wmL--lq
DATASET=shared/supermimic/expert/datasets/q1_bounded_v1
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

step "1/8 Checking the GPU"
if command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; then
  :
else
  echo "WARNING: nvidia-smi not found or failed. Training needs an NVIDIA GPU driver."
fi
echo "Free disk in $HOME: $(df -h "$HOME" | awk 'NR==2 {print $4}') (about 10 GB needed)"

step "2/8 Miniconda"
if [[ ! -x $CONDA_DIR/bin/conda ]]; then
  installer=$(dirname "$CONDA_DIR")/miniconda-installer.sh
  download https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh "$installer"
  bash "$installer" -b -p "$CONDA_DIR"
  rm -f "$installer"
  [[ $CONDA_INIT == 1 ]] && "$CONDA_DIR/bin/conda" init bash >/dev/null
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

step "3/8 Project code ($DIR)"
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

step "4/8 Python environment $ENV_NAME (first time: 10-30 min, PyTorch is ~3 GB)"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" --override-channels -c conda-forge python=3.11 pip
fi
conda activate "$ENV_NAME"
retry 3 pip install -r requirements.txt
pip install --no-deps -e .
pip install gdown scipy

step "5/8 CUDA check"
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
  || fail "PyTorch cannot see the GPU. This PyTorch build (CUDA 12.8) needs NVIDIA driver 570 or newer; the driver version is printed in step 1."

step "6/8 Pole warmup checkpoint"
if [[ ! -s $WARMUP ]]; then
  mkdir -p "$(dirname "$WARMUP")"
  retry 3 gdown "$WARMUP_ID" --output "$(dirname "$WARMUP")/"
fi
[[ -s $WARMUP ]] || fail "warmup checkpoint missing after download: $WARMUP"
echo "Found $WARMUP"

step "7/8 Soccer expert checkpoint and dataset"
if [[ ! -s $EXPERT ]]; then
  mkdir -p "$(dirname "$EXPERT")"
  retry 3 gdown "$EXPERT_ID" --output "$(dirname "$EXPERT")/"
fi
[[ $(sha256sum "$EXPERT" | cut -d' ' -f1) == "$EXPERT_SHA256" ]] \
  || fail "$EXPERT has the wrong SHA-256; delete it and re-run"
echo "Found $EXPERT"
if [[ ! -s $DATASET/manifest.json ]]; then
  zip=logs/emen7030/q1_bounded_v1.zip
  mkdir -p logs/emen7030
  [[ -s $zip ]] || retry 3 gdown "$DATASET_ID" --output "$zip"
  # the archive holds expert/datasets/q1_bounded_v1/...
  python -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall('shared/supermimic')" "$zip"
  rm -f "$zip"
fi
[[ -s $DATASET/manifest.json ]] || fail "soccer dataset missing after download: $DATASET"
echo "Found $DATASET ($(ls "$DATASET"/*.npz | wc -l) episodes)"

step "8/8 Pole preflight"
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

# Soccer training asks for 8 GB plus 4 GB left free for others by default.
free_gb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | awk '{printf "%.1f", $1 / 1024}')
if [[ -n $free_gb && -z ${GPU_GB:-} ]] && awk "BEGIN {exit !($free_gb < 12.5)}"; then
  export GPU_RESERVE_GB=0.5
  export GPU_GB=$(awk "BEGIN {g = $free_gb - 1; print (g > 8 ? 8 : g)}")
  echo "GPU has ${free_gb} GB free: soccer training will use GPU_GB=$GPU_GB GPU_RESERVE_GB=$GPU_RESERVE_GB"
fi

echo
echo "Setup complete."
if [[ $START != 1 ]]; then
  echo "START=0, so training was not started. To start it:"
  echo "  cd $DIR && source $CONDA_DIR/bin/activate $ENV_NAME"
  echo "  ${DEVICE:+DEVICE=$DEVICE }${GPU_GB:+GPU_GB=$GPU_GB GPU_RESERVE_GB=$GPU_RESERVE_GB }nohup bash scripts/emen7030/run_everything.sh > logs/emen7030/run_everything.log 2>&1 &"
  exit 0
fi
if pgrep -f "scripts/emen7030/run_(everything|all|kicking).sh" >/dev/null; then
  echo "Training is already running; not starting a second copy."
else
  DEVICE=$DEVICE nohup bash scripts/emen7030/run_everything.sh > logs/emen7030/run_everything.log 2>&1 &
  sleep 5
  echo "Training started in the background (process $!)."
fi
cat <<EOF

Check progress any time (new terminal):
  cd $DIR
  tail -3 logs/emen7030/run_everything.log   which task is running
  tail -5 logs/emen7030/run_kicking.log      soccer kicking progress
  tail -5 logs/emen7030/run_all.log          pole weaving progress
  nvidia-smi

Lock the screen when you leave; do not log out or shut down.
If training is ever stopped, run this same command again: finished runs are
skipped and the interrupted one resumes.
  ${WORKDIR:+WORKDIR=$WORKDIR }${ENV_NAME:+ENV_NAME=$ENV_NAME }bash $0
EOF

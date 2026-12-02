#!/bin/bash
# Environment for robomimic FAS runs on gpu2.  Usage:  source scripts/fas/robomimic_env.sh
source ~/miniconda3/etc/profile.d/conda.sh && conda activate dppo-robomimic
_REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)
export PYTHONPATH=$_REPO
export DPPO_DATA_DIR=${DPPO_DATA_DIR:-$HOME/project/dppo-fas-runs/data}
export DPPO_LOG_DIR=${DPPO_LOG_DIR:-$HOME/project/dppo-fas-runs/log}
export MUJOCO_GL=egl
export WANDB_MODE=disabled

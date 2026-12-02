#!/bin/bash
# Lift (robomimic) RQ1: DPPO + uniform DR vs DPPO + FAS+LP gate over cube start-position bins.
#   bash scripts/fas/run_lift.sh <uniform|fasp|sgs> <seed> [gpu] [extra hydra overrides...]
# Logs: ~/project/dppo-fas-runs/logs/lift_<method>_s<seed>.log
set -e
METHOD=$1; SEED=$2; GPU=${3:-0}; shift $(( $# < 3 ? $# : 3 ))
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
source scripts/fas/robomimic_env.sh
case $METHOD in
  uniform) CFG=ft_ppo_diffusion_mlp_uniform; OV=() ;;
  fasp)    CFG=ft_ppo_diffusion_mlp_fas; OV=(method=fasp1) ;;
  sgs)     CFG=ft_ppo_diffusion_mlp_fas; OV=(method=sgs fas.score=frontier fas.beta=1.0) ;;
  *) echo "unknown method $METHOD"; exit 1 ;;
esac
mkdir -p ~/project/dppo-fas-runs/logs
CUDA_VISIBLE_DEVICES=$GPU python script/run.py --config-dir=cfg/robomimic/finetune/lift --config-name=$CFG \
  seed=$SEED wandb=null "${OV[@]}" "$@" > ~/project/dppo-fas-runs/logs/lift_${METHOD}_s${SEED}.log 2>&1

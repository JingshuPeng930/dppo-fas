#!/bin/bash
# H1 on robomimic tasks: train one setting on the task's default condition grid, then evaluate its final checkpoint.
#   bash scripts/fas/run_rq2_task.sh <task: lift|can|square|transport> <sampler: uniform|fas|fasp|sgs> <reward: sparse|pbrs> <seed> [gpu] [n_itr]
# Logs: ~/project/dppo-fas-runs/logs/h1/
TASK=$1; S=$2; R=$3; SEED=$4; GPU=${5:-0}; NITR=${6:-40}
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
source scripts/fas/robomimic_env.sh
case $S in
  uniform) SOV=(fas.beta=0.0) ;;
  fas)     SOV=(fas.score=failure fas.alpha=3.0 fas.beta=0.9) ;;
  fasp)    SOV=(fas.score=failure_progress fas.alpha=3.0 fas.beta=0.9 ++fas.lp_floor=0.25) ;;
  sgs)     SOV=(fas.score=frontier fas.beta=1.0) ;;
  *) echo "sampler $S"; exit 1 ;;
esac
case $R in
  sparse) ROV=() ;;
  pbrs)   ROV=(++env.wrappers.robomimic_placement.potential_coef=20.0 ++env.wrappers.robomimic_placement.potential_gamma=0.999) ;;
  *) echo "reward $R"; exit 1 ;;
esac
TAG=${TASK}_${S}_${R}_i${NITR}
export WANDB_MODE=online DPPO_WANDB_ENTITY=${DPPO_WANDB_ENTITY:-binghong0727-carnegie-mellon-university}
WB=(wandb.project=dppo-fas-robomimic-h1 "wandb.run=${TAG}_s${SEED}")
[ "${WANDB:-1}" = "1" ] || WB=(wandb=null)
LOGS=~/project/dppo-fas-runs/logs/h1; mkdir -p $LOGS
RUNDIR=$DPPO_LOG_DIR/robomimic-h1/$TAG/seed$SEED
CUDA_VISIBLE_DEVICES=$GPU python script/run.py --config-dir=cfg/robomimic/finetune/$TASK --config-name=ft_ppo_diffusion_mlp_fas \
  logdir=$RUNDIR method=$TAG seed=$SEED "${WB[@]}" train.n_train_itr=$NITR ++env.reward_shaping=false "${ROV[@]}" "${SOV[@]}" \
  > $LOGS/${TAG}_s${SEED}.log 2>&1 || echo "train exited with $?" >> $LOGS/${TAG}_s${SEED}.log
CK=$(ls $RUNDIR/checkpoint/state_*.pt | sort -V | tail -1)
CUDA_VISIBLE_DEVICES=$GPU python script/run.py --config-dir=cfg/robomimic/eval/$TASK --config-name=eval_diffusion_mlp_placement \
  base_policy_path=$CK ft_denoising_steps=10 eval_grid=$TAG logdir=$RUNDIR/eval_train > $LOGS/${TAG}_s${SEED}_eval.log 2>&1
echo "done $TAG seed $SEED"

#!/bin/bash
# RQ2 ablation on Lift: train one setting, then evaluate its final checkpoint on its own train grid.
#   bash scripts/fas/run_lift_rq2.sh <width_cm: 5|10|15> <sampler: uniform|fas|fasp|sgs|sgsup|sgsdown|ffloor> <reward: sparse|dense|dsucc|pbrs> <seed> [gpu] [n_itr]
# Grid: 5 x 5 bin centres linspace(-W, W, 5), half width W/4 (contiguous). Logs: ~/project/dppo-fas-runs/logs/rq2/
set -e
W=$1; S=$2; R=$3; SEED=$4; GPU=${5:-0}; NITR=${6:-40}
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
source scripts/fas/robomimic_env.sh
case $W in
  5)  C="[-0.05,-0.025,0.0,0.025,0.05]";  HW=0.0125 ;;
  10) C="[-0.10,-0.05,0.0,0.05,0.10]";    HW=0.025 ;;
  15) C="[-0.15,-0.075,0.0,0.075,0.15]";  HW=0.0375 ;;
  *) echo "width $W"; exit 1 ;;
esac
case $S in
  uniform) SOV=(fas.beta=0.0) ;;
  fas)     SOV=(fas.score=failure fas.alpha=3.0 fas.beta=0.9) ;;
  fasp)    SOV=(fas.score=failure_progress fas.alpha=3.0 fas.beta=0.9 ++fas.lp_floor=0.25) ;;
  sgs)     SOV=(fas.score=frontier fas.beta=1.0) ;;
  sgsup)   SOV=(fas.score=frontier fas.beta=1.0 fas.target=0.9 ++fas.target_end=0.4 ++fas.target_anneal=$NITR) ;;   # success-first curriculum
  sgsdown) SOV=(fas.score=frontier fas.beta=1.0 fas.target=0.4 ++fas.target_end=0.9 ++fas.target_anneal=$NITR) ;; # failure-first control
  ffloor)  SOV=(fas.score=failure_floor fas.alpha=3.0 fas.beta=0.9 ++fas.succ_min=0.05 ++fas.succ_floor=0.01) ;;
  *) echo "sampler $S"; exit 1 ;;
esac
ROV=()
case $R in
  sparse) RS=false ;;
  dense)  RS=true ;;                                   # raw robosuite staged reward (reward-hacked in our runs)
  dsucc)  RS=true; ROV=(++env.wrappers.robomimic_placement.shaping_scale=0.1) ;;   # success-dominant dense reward (too weak)
  pbrs)   RS=false; ROV=(++env.wrappers.robomimic_placement.potential_coef=20.0 ++env.wrappers.robomimic_placement.potential_gamma=0.999) ;;  # sparse + potential-based shaping
  *) echo "reward $R"; exit 1 ;;
esac
TAG=w${W}_${S}_${R}_i${NITR}
# wandb (set WANDB=0 to disable); entity defaults to the group account (override with DPPO_WANDB_ENTITY)
if [ "${WANDB:-1}" = "1" ]; then
  export WANDB_MODE=online DPPO_WANDB_ENTITY=${DPPO_WANDB_ENTITY:-binghong0727-carnegie-mellon-university}
  WB=(wandb.project=dppo-fas-robomimic-lift "wandb.run=${TAG}_s${SEED}")
else
  WB=(wandb=null)
fi
GRID=("env.wrappers.robomimic_placement.condition_space.object_dx=$C" "env.wrappers.robomimic_placement.condition_space.object_dy=$C" "env.wrappers.robomimic_placement.half_width=$HW")
LOGS=~/project/dppo-fas-runs/logs/rq2; mkdir -p $LOGS
RUNDIR=$DPPO_LOG_DIR/robomimic-rq2/$TAG/seed$SEED
CUDA_VISIBLE_DEVICES=$GPU python script/run.py --config-dir=cfg/robomimic/finetune/lift --config-name=ft_ppo_diffusion_mlp_fas \
  logdir=$RUNDIR method=$TAG seed=$SEED "${WB[@]}" train.n_train_itr=$NITR ++env.reward_shaping=$RS "${ROV[@]}" "${SOV[@]}" "${GRID[@]}" \
  > $LOGS/${TAG}_s${SEED}.log 2>&1 || echo "train exited with $? (continuing to eval if a checkpoint exists)" >> $LOGS/${TAG}_s${SEED}.log
CK=$(ls $RUNDIR/checkpoint/state_*.pt | sort -V | tail -1)
CUDA_VISIBLE_DEVICES=$GPU python script/run.py --config-dir=cfg/robomimic/eval/lift --config-name=eval_diffusion_mlp_placement \
  base_policy_path=$CK ft_denoising_steps=10 eval_grid=$TAG logdir=$RUNDIR/eval_train "${GRID[@]}" \
  > $LOGS/${TAG}_s${SEED}_eval.log 2>&1
echo "done $TAG seed $SEED"

#!/bin/bash
# RQ3 on robomimic: RL source run that saves its successful training episodes, then RFT (diffusion BC from the
# same pretrained checkpoint on those successes, no new env interaction), then eval of both on the same grid.
#   bash scripts/fas/run_rq3_task.sh <task: lift|can|square> <source: uniform|fas|frozen> <seed> [gpu] [n_itr] [reward: sparse|pbrs]
#   frozen = the pretrained policy collecting data with the same exploration noise but no updates (actor lr 0):
#            plain rejection sampling, the "no RL" control.
# Logs: ~/project/dppo-fas-runs/logs/rq3/
TASK=$1; S=$2; SEED=$3; GPU=${4:-0}; NITR=${5:-40}; RW=${6:-sparse}
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
source scripts/fas/robomimic_env.sh
case $S in
  uniform) SOV=(fas.beta=0.0) ;;
  fas)     SOV=(fas.score=failure fas.alpha=3.0 fas.beta=0.9) ;;
  frozen)  SOV=(fas.beta=0.0 train.actor_lr=0.0 train.actor_lr_scheduler.min_lr=0.0) ;;
  *) echo "source $S"; exit 1 ;;
esac
case $RW in
  sparse) ROV=(); TAG=${TASK}_${S}_rq3_i${NITR} ;;
  pbrs)   ROV=(++env.wrappers.robomimic_placement.potential_coef=20.0 ++env.wrappers.robomimic_placement.potential_gamma=0.999)
          TAG=${TASK}_${S}_pbrs_rq3_i${NITR} ;;   # dense (potential-based) reward; success = task success check
  *) echo "reward $RW"; exit 1 ;;
esac
export WANDB_MODE=online DPPO_WANDB_ENTITY=${DPPO_WANDB_ENTITY:-binghong0727-carnegie-mellon-university}
WB=(wandb.project=dppo-fas-robomimic-rq3 "wandb.run=${TAG}_s${SEED}")
[ "${WANDB:-1}" = "1" ] || WB=(wandb=null)
LOGS=~/project/dppo-fas-runs/logs/rq3; mkdir -p $LOGS
RUNDIR=$DPPO_LOG_DIR/robomimic-rq3/$TAG/seed$SEED
CUDA_VISIBLE_DEVICES=$GPU python script/run.py --config-dir=cfg/robomimic/finetune/$TASK --config-name=ft_ppo_diffusion_mlp_fas \
  logdir=$RUNDIR method=$TAG seed=$SEED "${WB[@]}" train.n_train_itr=$NITR ++env.reward_shaping=false \
  fas.save_success_trajs=true "${ROV[@]}" "${SOV[@]}" > $LOGS/${TAG}_s${SEED}.log 2>&1 || echo "train exited with $?" >> $LOGS/${TAG}_s${SEED}.log
# RL policy eval (fine-tuned denoising steps, like the H1/H2 evals)
CK=$(ls $RUNDIR/checkpoint/state_*.pt | sort -V | tail -1)
CUDA_VISIBLE_DEVICES=$GPU python script/run.py --config-dir=cfg/robomimic/eval/$TASK --config-name=eval_diffusion_mlp_placement \
  base_policy_path=$CK ft_denoising_steps=10 eval_grid=$TAG logdir=$RUNDIR/eval_rl > $LOGS/${TAG}_s${SEED}_eval_rl.log 2>&1
# RFT on the run's successes, then eval as a plain diffusion policy
RFTDIR=$RUNDIR/rft
CUDA_VISIBLE_DEVICES=$GPU python script/run.py --config-dir=cfg/robomimic/rft/$TASK --config-name=rft_diffusion_mlp \
  source=$TAG traj_dirs=$RUNDIR seed=$SEED logdir=$RFTDIR > $LOGS/${TAG}_s${SEED}_rft.log 2>&1
RCK=$(ls $RFTDIR/checkpoint/state_*.pt | sort -V | tail -1)
CUDA_VISIBLE_DEVICES=$GPU python script/run.py --config-dir=cfg/robomimic/eval/$TASK --config-name=eval_diffusion_mlp_placement \
  base_policy_path=$RCK ft_denoising_steps=0 eval_grid=${TAG}_rft logdir=$RFTDIR/eval > $LOGS/${TAG}_s${SEED}_eval_rft.log 2>&1
echo "done $TAG seed $SEED"

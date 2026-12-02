#!/bin/bash
# Runs inside tmux session "lift". One training job per GPU; each job gets its own tmux window.
# GPU 4 is used only after the main Lift batch (uniform vs FAS+LP) and its evals have exited.
R=/home/binghong/project/dppo-fas-runs; L=$R/gpu_locks; REPO=/home/binghong/project/dppo-fas
mkdir -p $L
GPUS=(0 1 2 3 5 6 7 4)
free_gpu() {
  for g in "${GPUS[@]}"; do
    if [ $g = 4 ] && pgrep -f "config-name=ft_ppo_diffusion_mlp_uniform|method=fasp1|eval_after.sh" > /dev/null; then continue; fi
    if mkdir $L/$g 2>/dev/null; then echo $g; return 0; fi
  done
  return 1
}
while read W S RW SEED NITR; do
  [ -z "$W" ] && continue
  while ! G=$(free_gpu); do sleep 30; done
  NAME=w${W}-${S}-${RW}-s${SEED}
  echo "$(date '+%F %T') start $NAME ($NITR itr) on GPU $G"
  tmux new-window -d -t lift -n $NAME "bash $REPO/scripts/fas/run_lift_rq2.sh $W $S $RW $SEED $G $NITR; rmdir $L/$G; echo finished; sleep 600"
  sleep 20
done < ${JOBS:-$R/rq2_jobs.txt}
echo "$(date '+%F %T') all jobs started"

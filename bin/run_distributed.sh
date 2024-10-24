#!/bin/bash


# Exit immediately if a command exits with a non-zero status
set -e

# Distributed training settings for single node
export MASTER_ADDR="localhost"
export MASTER_PORT="12355"
export DATA_PATH="/scr/data/imagenet" 
# export DATA_PATH="/home/${USER}/data/imagenette2"
output_dir="/home/${USER}/projects/mae/output_dir/annealed_checkpoints"
export RANK=0
export WORLD_SIZE=8
echo "Running MAE pretraining script..."
for task_id in 0 1; do
    if [ $task_id -gt 0 ]; then
        resume="--resume ${output_dir}/checkpoint-before-annealing_task_$((task_id-1))"
    else
        resume=""
    fi
    torchrun --nnodes=1 --nproc-per-node=8 main_pretrain.py --epochs=1 --lr_scheduler="inverse_sqrt_infinite" --batch_size=512 --task_id=$task_id $resume
done

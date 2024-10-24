#!/bin/bash

export DATA_PATH="/scr/data/imagenet" 
# export DATA_PATH="/home/${USER}/data/imagenette2"
output_dir="/home/${USER}/projects/mae/output_dir/annealed_checkpoints"


for task_id in 0 1; do
    if [ $task_id -gt 0 ]; then
        resume="--resume ${output_dir}/checkpoint-before-annealing_task_$((task_id-1))"
    else
        resume=""
    fi
    python main_pretrain.py --epochs=1 --lr_scheduler="inverse_sqrt_infinite" --batch_size=512 --task_id=$task_id $resume
done

# Imagenet max 
#!/bin/bash

# # Exit immediately if a command exits with a non-zero status
# set -e

# # Distributed training settings for single node
# export MASTER_ADDR="localhost"
# export MASTER_PORT="12355"

# # export DATA_PATH="/scr/data/imagenet" 


# export DATA_PATH="/home/${USER}/data/imagenette2"
# output_dir="/home/${USER}/projects/mae/output_dir/annealed_checkpoints"
# # export WORLD_SIZE=$(rocm-smi --showdevice | grep -c "GPU")  # Number of GPUs on the node
# export RANK=0
# export WORLD_SIZE=8
# echo "Running MAE pretraining script..."
# torchrun --nnodes=1 --nproc-per-node=8 main_pretrain.py --epochs=1 --lr_scheduler="inverse_sqrt_infinite" --batch_size=4 --blr=1.5e-4 --task_id=1 \
# --resume ${output_dir}/checkpoint-before-annealing_task_0

echo $0
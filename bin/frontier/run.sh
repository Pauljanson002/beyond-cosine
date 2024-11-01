#!/bin/bash

export DATA_PATH="/lustre/orion/bif151/scratch/pauljanson002/data/imagenet/" 
# export DATA_PATH="/home/${USER}/data/imagenette2"
output_dir="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/output_dir/annealed_checkpoints"


python main_pretrain.py --epochs=1 --lr_scheduler="cosine" --batch_size=512 --task_id=0
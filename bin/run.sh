#!/bin/bash

export DATA_PATH="${HOME}/data/imagenette2" 

output_dir="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/output_dir/annealed_checkpoints"



# Set variables for dynamic name generation
prefix="baseline"
model="mae_vit_B16"  # Replace with the actual model name variable if available
task_id=0
lr_scheduler="cosine"
batch_size=32
blr="1.5e-4"

# Generate the name based on the parameters
# name="${prefix}_${model}_task${task_id}_sched${lr_scheduler}_bs${batch_size}_blr${blr}"
name="easy"

output_dir="output_dir/${name}"
mkdir -p $output_dir
resume=$(ls -t ${output_dir}/checkpoint-epoch_*_task_${task_id} | tail -n 1)

epochs=2

if [ -n "$resume" ]; then
    echo "Resuming from checkpoint: $resume"
    srun python main_pretrain.py \
        --epochs=$epochs \
        --blr=$blr \
        --lr_scheduler=$lr_scheduler \
        --batch_size=$batch_size \
        --task_id=$task_id \
        --warmup_epochs=40 \
        --output_dir=$output_dir \
        --num_workers=4 \
        --name=$name \
        --resume=$resume
else
    srun python main_pretrain.py \
        --epochs=$epochs \
        --blr=$blr \
        --lr_scheduler=$lr_scheduler \
        --batch_size=$batch_size \
        --task_id=$task_id \
        --warmup_epochs=40 \
        --output_dir=$output_dir \
        --num_workers=4 \
        --name=$name
fi
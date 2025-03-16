#!/bin/bash
#SBATCH -A bif151
#SBATCH -J mae_pretraining
#SBATCH -o /lustre/orion/bif151/world-shared/btherien/mae/log/%j.out
#SBATCH -e /lustre/orion/bif151/world-shared/btherien/mae/log/%j.err
#SBATCH -t 2:00:00
#SBATCH -p batch
#SBATCH -N 2
#SBATCH --cpus-per-task 7
#SBATCH --ntasks 16
#SBATCH --mail-type FAIL 
#SBATCH --mail-user benjtherien@gmail.com
#SBATCH --signal=SIGUSR1@900 


echo "entering job"

# Exit immediately if a command exits with a non-zero status
# set -e



source /lustre/orion/bif151/world-shared/btherien/mae/setup_ben.sh
export DATA_PATH="/lustre/orion/bif151/proj-shared/data_shared/inf_lr_image_datasets/" 
# export DATA_PATH="/home/${USER}/data/imagenette2"

# Set variables for dynamic name generation
prefix=$1



echo "After prefix"
# Scheduler selection logic based on prefix
if [[ "$prefix" == *"bl2"* ]]; then
    echo "Using cosine scheduler"
    lr_scheduler="cosine"
elif [[ "$prefix" == *"inf_cos"* ]]; then
    echo "Using cosine cooldown scheduler"
    lr_scheduler="cosine_cooldown_infinite"
elif [[ "$prefix" == *"inf_sqrt"* ]]; then
    echo "Using inverse square root scheduler"
    lr_scheduler="inverse_sqrt_infinite"
else
    echo $prefix
    echo "Unknown prefix. Exiting."
    exit 1
fi

# Set reduction factor based on prefix
if [[ "$prefix" == *"no_buf"* ]]; then
    reduction_factor=0
else
    reduction_factor=0.05
fi


# If prefix has full_baseline reduce the reduction factor=1
if [[ "$prefix" == *"full_baseline"* ]]; then
    echo "Using full baseline"
    reduction_factor=1
fi

echo "setting args"


model="mae_vit_B16"  # Replace with the actual model name variable if available

# lr_scheduler="cosine"
cooldown_ratio=$2
constant_lr_ratio=$3
task_id=$4

task_id=3
reduction_factor=0
cooldown_ratio=0.3
constant_lr_ratio=0.25
batch_size=256
blr="1.5e-4"
epochs=300

# Generate the name based on the parameters
if [[ "$prefix" == *"bl2"* ]]; then
    name="${prefix}-${model}-task${task_id}-sched${lr_scheduler}-bs${batch_size}-blr${blr}"
else
    name="${prefix}-${model}-task${task_id}-sched${lr_scheduler}-bs${batch_size}-blr${blr}-clrr${constant_lr_ratio}-cdr${cooldown_ratio}"
fi
# name="${prefix}_${model}_task${task_id}_sched${lr_scheduler}_bs${batch_size}_blr${blr}_clrr${constant_lr_ratio}_cdr${cooldown_ratio}"

output_dir="/lustre/orion/bif151/world-shared/btherien/mae/output_dir/${name}"
mkdir -p $output_dir
# resume=$(ls -t ${output_dir}/checkpoint-epoch_*_task_${task_id} | tail -n 1)

export NCCL_SOCKET_FAMILY=AF_INET
export MASTER_ADDR=$(hostname -i | awk '{print $1}')
export MASTER_PORT=29400

export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1000

echo "Master node IP: $MASTER_ADDR"
echo "Master port: $MASTER_PORT"
echo "Number of nodes: $SLURM_JOB_NUM_NODES"

echo "Running MAE pretraining script... on $task_id"


echo "running command"

srun --cpus-per-task=$SLURM_CPUS_PER_TASK python main_pretrain.py \
    --epochs=$epochs \
    --blr=$blr \
    --lr_scheduler=$lr_scheduler \
    --batch_size=$batch_size \
    --task_id=$task_id \
    --warmup_epochs=40 \
    --output_dir=$output_dir \
    --num_workers=$SLURM_CPUS_PER_TASK \
    --cooldown_ratio=$cooldown_ratio \
    --constant_lr_ratio=$constant_lr_ratio \
    --reduction_factor=$reduction_factor \
    --name=$name
# if [ -n "$resume" ]; then
#     echo "Resuming from checkpoint: $resume"
#     srun --cpus-per-task=$SLURM_CPUS_PER_TASK python main_pretrain.py \
#         --epochs=$epochs \
#         --blr=$blr \
#         --lr_scheduler=$lr_scheduler \
#         --batch_size=$batch_size \
#         --task_id=$task_id \
#         --warmup_epochs=40 \
#         --output_dir=$output_dir \
#         --num_workers=$SLURM_CPUS_PER_TASK \
#         --cooldown_ratio=$cooldown_ratio \
#         --constant_lr_ratio=$constant_lr_ratio \
#         --reduction_factor=$reduction_factor \
#         --name=$name \
#         --resume=$resume
# else
#     if [ $task_id -eq 0 ] || [[ "$prefix" == *"full_baseline"* ]]; then
#         echo "Starting from scratch"
#         srun --cpus-per-task=$SLURM_CPUS_PER_TASK python main_pretrain.py \
#             --epochs=$epochs \
#             --blr=$blr \
#             --lr_scheduler=$lr_scheduler \
#             --batch_size=$batch_size \
#             --task_id=$task_id \
#             --warmup_epochs=40 \
#             --output_dir=$output_dir \
#             --num_workers=$SLURM_CPUS_PER_TASK \
#             --cooldown_ratio=$cooldown_ratio \
#             --constant_lr_ratio=$constant_lr_ratio \
#             --reduction_factor=$reduction_factor \
#             --name=$name
#     else
#         old_task_id=$((task_id - 1))
#         if [[ "$prefix" == *"bl2"* ]]; then
#             old_name="${prefix}-${model}-task${old_task_id}-sched${lr_scheduler}-bs${batch_size}-blr${blr}"
#         else
#             old_name="${prefix}-${model}-task${old_task_id}-sched${lr_scheduler}-bs${batch_size}-blr${blr}-clrr${constant_lr_ratio}-cdr${cooldown_ratio}"
#         fi
#         old_output_dir="/lustre/orion/bif151/world-shared/btherien/mae/output_dir/${old_name}"
#         old_resume=$(ls -t ${old_output_dir}/annealed_checkpoints/checkpoint-before-annealing_task_${old_task_id} | tail -n 1)
#         if [ -z "$old_resume" ]; then
#             echo "No checkpoint found for task_id: $old_task_id. Exiting."
#             exit 1
#         fi
#         echo "Starting from old checkpoint: $old_resume"
#         srun --cpus-per-task=$SLURM_CPUS_PER_TASK python main_pretrain.py \
#             --epochs=$epochs \
#             --blr=$blr \
#             --lr_scheduler=$lr_scheduler \
#             --batch_size=$batch_size \
#             --task_id=$task_id \
#             --warmup_epochs=40 \
#             --output_dir=$output_dir \
#             --num_workers=$SLURM_CPUS_PER_TASK \
#             --cooldown_ratio=$cooldown_ratio \
#             --constant_lr_ratio=$constant_lr_ratio \
#             --reduction_factor=$reduction_factor \
#             --name=$name \
#             --resume=$old_resume
#     fi
# fi
#!/bin/bash
#SBATCH -A bif151
#SBATCH -J mae_pretraining
#SBATCH -o /lustre/orion/bif151/scratch/pauljanson002/slurm/%j.out
#SBATCH -e /lustre/orion/bif151/scratch/pauljanson002/slurm/%j.err
#SBATCH -t 2:00:00
#SBATCH -p batch
#SBATCH -N 2
#SBATCH --cpus-per-task 7
#SBATCH --ntasks 16
#SBATCH --mail-type FAIL 
#SBATCH --mail-user pauljanson002@gmail.com
#SBATCH --signal=SIGUSR1@600 

set -e
source /lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/setup.sh
export DATA_PATH="/lustre/orion/bif151/scratch/pauljanson002/data/" 
# export DATA_PATH="/home/${USER}/data/imagenette2"

orig_prefix=$1

# Scheduler selection logic based on prefix
if [[ "$orig_prefix" == *"bl"* ]]; then
    echo "Using cosine scheduler"
    lr_scheduler="cosine"
elif [[ "$orig_prefix" == *"inf_cos"* ]]; then
    echo "Using cosine cooldown scheduler"
    lr_scheduler="cosine_cooldown_infinite"
elif [[ "$orig_prefix" == *"inf_sqrt"* ]]; then
    echo "Using inverse square root scheduler"
    lr_scheduler="inverse_sqrt_infinite"
else
    echo $orig_prefix
    echo "Unknown prefix. Exiting."
    exit 1
fi

cooldown_ratio=$2
constant_lr_ratio=$3

prefix="${orig_prefix}_linprobe"
model="mae_vit_B16" # Replace with the actual model name variable if available
finetune_model="vit_base_patch16"

orig_batch_size=256
batch_size=256
blr=0.1
orig_blr="1.5e-4"
epochs=90
task_id=$4
ckpt_id=$5
# Generate the name based on the parameters
if [[ "$orig_prefix" == *"bl"* ]]; then
    name="${prefix}_${finetune_model}_task${task_id}_with_chkpt_${ckpt_id}_sched${lr_scheduler}_bs${batch_size}_blr${blr}"
    orig_name="${orig_prefix}_${model}_task${ckpt_id}_sched${lr_scheduler}_bs${orig_batch_size}_blr${orig_blr}"
else
    name="${prefix}_${finetune_model}_task${task_id}_with_chkpt_${ckpt_id}_sched${lr_scheduler}_bs${batch_size}_blr${blr}_clrr${constant_lr_ratio}_cdr${cooldown_ratio}"
    orig_name="${orig_prefix}_${model}_task${ckpt_id}_sched${lr_scheduler}_bs${orig_batch_size}_blr${orig_blr}_clrr${constant_lr_ratio}_cdr${cooldown_ratio}"
fi
ckpt_dir="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/output_dir/${orig_name}"
output_dir="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/output_dir/${name}"
mkdir -p $output_dir
finetune=$(ls -t ${ckpt_dir}/checkpoint-epoch_*_task_${ckpt_id} | tail -n 1)

resume=$(ls -t ${output_dir}/checkpoint-epoch_*_task_${task_id} | tail -n 1)
export NCCL_SOCKET_FAMILY=AF_INET
export MASTER_ADDR=$(hostname -i | awk '{print $1}')
export MASTER_PORT=29400


export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1000

echo "Master node IP: $MASTER_ADDR"
echo "Master port: $MASTER_PORT"
echo "Number of nodes: $SLURM_JOB_NUM_NODES"

echo "Running MAE pretraining script..."


if [ -n "$finetune" ]; then
    echo "Finetuning from checkpoint: $finetune"
else
    echo "Unable to find finetune checkpoint. Exiting."
    exit 1
fi


if [ -n "$resume" ]; then
    echo "Resuming from checkpoint: $resume"
    srun --cpus-per-task=$SLURM_CPUS_PER_TASK python main_linprobe.py \
        --epochs=$epochs \
        --blr=$blr \
        --batch_size=$batch_size \
        --task_id=$task_id \
        --output_dir=$output_dir \
        --name=$name \
        --finetune=$finetune \
        --resume=$resume \
        --num_workers=$SLURM_CPUS_PER_TASK
else
    echo "Starting from scratch"
    srun --cpus-per-task=$SLURM_CPUS_PER_TASK python main_linprobe.py \
        --epochs=$epochs \
        --blr=$blr \
        --batch_size=$batch_size \
        --task_id=$task_id \
        --output_dir=$output_dir \
        --name=$name \
        --finetune=$finetune \
        --num_workers=$SLURM_CPUS_PER_TASK
fi


tensorboard --logdir_spec inf_sqrt:/lustre/orion/bif151/scratch/pauljanson002/projects/mae/output_dir/inf_sqrt_linprobe_vit_base_patch16_task0_with_chkpt_2_schedinverse_sqrt_infinite_bs256_blr0.1_clrr0.25_cdr0.3/tensorboard,inf_cos:/lustre/orion/bif151/scratch/pauljanson002/projects/mae/output_dir/inf_cos_linprobe_vit_base_patch16_task0_with_chkpt_2_schedcosine_cooldown_infinite_bs256_blr0.1_clrr0.25_cdr0.5/tensorboard,bl2_linprobe:/lustre/orion/bif151/scratch/pauljanson002/projects/mae/output_dir/bl2_linprobe_vit_base_patch16_task0_with_chkpt_2_schedcosine_bs256_blr0.1/tensorboard

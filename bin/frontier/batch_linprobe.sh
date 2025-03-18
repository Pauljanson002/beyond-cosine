#!/bin/bash
#SBATCH -A bif151
#SBATCH -J mae_pretraining
#SBATCH -o /lustre/orion/bif151/scratch/pauljanson002/slurm/%j.out
#SBATCH -e /lustre/orion/bif151/scratch/pauljanson002/slurm/%j.err
#SBATCH -t 2:00:00
#SBATCH -p batch
#SBATCH -N 4
#SBATCH --cpus-per-task 7
#SBATCH --ntasks 32
#SBATCH --mail-type FAIL 
#SBATCH --mail-user pauljanson002@gmail.com
#SBATCH --signal=SIGUSR1@900 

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
elif [[ "$orig_prefix" == *"random"* ]]; then
    echo "Using random scheduler"
    lr_scheduler="random"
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

orig_batch_size=64
batch_size=512
blr=0.1
orig_blr="1.5e-4"
epochs=90
task_id=$4
ckpt_id=$5
# Generate the name based on the parameters
if [[ "$orig_prefix" == *"bl"* ]]; then
    name="${prefix}-${finetune_model}-task${task_id}-with-chkpt-${ckpt_id}-sched${lr_scheduler}-bs${batch_size}-blr${blr}"
    orig_name="${orig_prefix}-${model}-task${ckpt_id}-sched${lr_scheduler}-bs${orig_batch_size}-blr${orig_blr}"
else
    name="${prefix}-${finetune_model}-task${task_id}-with-chkpt-${ckpt_id}-sched${lr_scheduler}-bs${batch_size}-blr${blr}-clrr${constant_lr_ratio}-cdr${cooldown_ratio}"
    orig_name="${orig_prefix}-${model}-task${ckpt_id}-sched${lr_scheduler}-bs${orig_batch_size}-blr${orig_blr}-clrr${constant_lr_ratio}-cdr${cooldown_ratio}"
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
export NCCL_TIMEOUT=600000

echo "Master node IP: $MASTER_ADDR"
echo "Master port: $MASTER_PORT"
echo "Number of nodes: $SLURM_JOB_NUM_NODES"

echo "Running MAE pretraining script..."


if [ -n "$finetune" ]; then
    echo "Finetuning from checkpoint: $finetune"
elif [[ "$orig_prefix" == *"random"* ]]; then
    echo "Random initialization, no finetuning checkpoint needed"
    finetune="none"
else
    echo "Unable to find finetune checkpoint. Exiting."
    exit 1
fi


if [ $task_id -eq 0 ]; then
    nb_classes=1000
elif [ $task_id -eq 1 ]; then
    nb_classes=365
elif [ $task_id -eq 2 ]; then
    nb_classes=7
else
    echo "Invalid task_id. Exiting."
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
        --num_workers=$SLURM_CPUS_PER_TASK \
        --nb_classes=$nb_classes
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
        --num_workers=$SLURM_CPUS_PER_TASK \
        --nb_classes=$nb_classes
fi


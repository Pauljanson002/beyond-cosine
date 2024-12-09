#!/bin/bash
#SBATCH -A rrg-eugenium
#SBATCH -J mae_pretraining
#SBATCH -o /home/janson2/scratch/slurm/%j.out
#SBATCH -e /home/janson2/scratch/slurm/%j.err
#SBATCH -t 2:59:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=2G
#SBATCH --mail-type FAIL 
#SBATCH --mail-user pauljanson002@gmail.com
#SBATCH --signal=SIGUSR1@600 

source bin/narval/setup.sh

srun --ntasks $SLURM_NNODES --tasks-per-node=1 bash bin/narval/install_env.sh

srun --ntasks $SLURM_NNODES --tasks-per-node=1 bash bin/narval/copy_to_tmp.sh
source $SLURM_TMPDIR/env/bin/activate
cd $SLURM_TMPDIR/workspace

export DATA_PATH="$SLURM_TMPDIR/datasets/" 

orig_prefix=$1

cooldown_ratio=$2
constant_lr_ratio=$3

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

prefix="${orig_prefix}_linprobe"
model="mae_vit_B16" # Replace with the actual model name variable if available
finetune_model="vit_base_patch16"

orig_batch_size=256
batch_size=256
blr=0.1
orig_blr="1.5e-4"
epochs=90
task_id=0 # Task that we are going to test
ckpt_id=1 # Task that we are going to get the checkpoint from
# Generate the name based on the parameters
name="${prefix}_${finetune_model}_task${task_id}_with_chkpt_${ckpt_id}_sched${lr_scheduler}_bs${batch_size}_blr${blr}_clrr${constant_lr_ratio}_cdr${cooldown_ratio}"
orig_name="${orig_prefix}_${model}_task${ckpt_id}_sched${lr_scheduler}_bs${orig_batch_size}_blr${orig_blr}_clrr${constant_lr_ratio}_cdr${cooldown_ratio}"
ckpt_dir="$HOME/scratch/workspace/mae/outputs/${orig_name}"
output_dir="$HOME/scratch/workspace/mae/outputs/${name}"
mkdir -p $output_dir
finetune=$(ls -t ${ckpt_dir}/checkpoint-epoch_*_task_${ckpt_id} | tail -n 1)

resume=$(ls -t ${output_dir}/checkpoint-epoch_*_task_${task_id} | tail -n 1)
export NCCL_SOCKET_FAMILY=AF_INET
export MASTER_ADDR=$(hostname -i | awk '{print $1}')
export MASTER_PORT=$((10000 + $RANDOM % 10000))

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

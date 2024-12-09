#!/bin/bash
#SBATCH -A rrg-eugenium
#SBATCH -J mae_pretraining
#SBATCH -o /home/janson2/scratch/slurm/%j.out
#SBATCH -e /home/janson2/scratch/slurm/%j.err
#SBATCH -t 23:59:00
#SBATCH --mem-per-cpu=4G
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=32
#SBATCH --nodes=8
#SBATCH --mail-type FAIL 
#SBATCH --mail-user pauljanson002@gmail.com
#SBATCH --signal=SIGUSR1@600 

# Exit immediately if a command exits with a non-zero status


source bin/narval/setup.sh

srun --ntasks $SLURM_NNODES --tasks-per-node=1 bash bin/narval/install_env.sh

srun --ntasks $SLURM_NNODES --tasks-per-node=1 bash bin/narval/copy_to_tmp.sh
source $SLURM_TMPDIR/env/bin/activate
cd $SLURM_TMPDIR/workspace

export DATA_PATH="$SLURM_TMPDIR/datasets/" 
# export DATA_PATH="/home/${USER}/data/imagenette2"

# Set variables for dynamic name generation
prefix=$1

# Scheduler selection logic based on prefix
if [[ "$prefix" == *"bl"* ]]; then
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

model="mae_vit_B16"  # Replace with the actual model name variable if available
task_id=0
# lr_scheduler="cosine"
cooldown_ratio=$2
constant_lr_ratio=$3
batch_size=128
blr="1.5e-4"
epochs=300
seed=0
# Generate the name based on the parameters
name="${prefix}_${model}_task${task_id}_sched${lr_scheduler}_bs${batch_size}_blr${blr}_clrr${constant_lr_ratio}_cdr${cooldown_ratio}"

output_dir="$HOME/scratch/workspace/mae/outputs/${name}"
mkdir -p $output_dir
resume=$(ls -t ${output_dir}/checkpoint-epoch_*_task_${task_id} | tail -n 1)

export NCCL_SOCKET_FAMILY=AF_INET
export MASTER_ADDR=$(hostname -i | awk '{print $1}')
export MASTER_PORT=$((10000 + $RANDOM % 10000))

echo "Master node IP: $MASTER_ADDR"
echo "Master port: $MASTER_PORT"
echo "Number of nodes: $SLURM_JOB_NUM_NODES"



echo "Running MAE pretraining script..."

if [ -n "$resume" ]; then
    echo "Resuming from checkpoint: $resume"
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
        --seed=$seed \
        --name=$name \
        --resume=$resume
else
    if [ $task_id -eq 0 ]; then
        echo "Starting from scratch"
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
            --seed=$seed \
            --name=$name
    else
        old_task_id=$((task_id - 1))
        old_name="${prefix}_${model}_task${old_task_id}_sched${lr_scheduler}_bs${batch_size}_blr${blr}_clrr${constant_lr_ratio}_cdr${cooldown_ratio}"
        old_output_dir="$HOME/scratch/workspace/mae/outputs/${old_name}"
        old_resume=$(ls -t ${old_output_dir}/annealed_checkpoints/checkpoint-before-annealing_task_${old_task_id} | tail -n 1)
        echo "Starting from old checkpoint: $old_resume"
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
            --name=$name \
            --seed=$seed \
            --resume=$old_resume
    fi
fi


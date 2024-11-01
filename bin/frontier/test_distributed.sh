#!/bin/bash

set -e


# Set paths
export DATA_PATH="/lustre/orion/bif151/scratch/pauljanson002/data/imagenet/"


# Force IPv4
export NCCL_SOCKET_FAMILY=AF_INET

# Get master node information
export MASTER_ADDR=$(hostname -i | awk '{print $1}')
export MASTER_PORT=29400
# Print debug information
echo "Master node IP: $MASTER_ADDR"
echo "Master port: $MASTER_PORT"
echo "Number of nodes: $SLURM_JOB_NUM_NODES"
echo "GPUs per node: $SLURM_GPUS_PER_NODE"
echo "Tasks per node: $SLURM_NTASKS_PER_NODE"


# Additional debugging info
echo "Network interfaces:"
ip addr show hsn0
echo "Current IPv4 routes:"
ip -4 route

# Run the training
srun --cpu-bind=cores \
     python main_pretrain.py \
     --epochs=1 \
     --lr_scheduler="cosine" \
     --batch_size=512 \
     --task_id=0 \
     --data_path=$DATA_PATH
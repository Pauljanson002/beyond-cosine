#!/bin/bash

# Force IPv4
export NCCL_SOCKET_FAMILY=AF_INET

# Get master node IP
export MASTER_ADDR=$(hostname -i | awk '{print $1}')
export MASTER_PORT=29400

echo "Master node IP: $MASTER_ADDR"
echo "Master port: $MASTER_PORT"
echo "Number of nodes: $SLURM_JOB_NUM_NODES"
echo "GPUs per node: $SLURM_GPUS_PER_NODE"

# Run the test
srun --cpu-bind=cores \
     python test_distributed.py
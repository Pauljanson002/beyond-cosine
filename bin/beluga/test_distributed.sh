#!/bin/bash
#SBATCH -A rrg-eugenium
#SBATCH -J mae_pretraining
#SBATCH -o /home/janson2/scratch/slurm/%j.out
#SBATCH -e /home/janson2/scratch/slurm/%j.err
#SBATCH -t 0:30:00
#SBATCH --mem-per-cpu=4G
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=8
#SBATCH --gpus-per-task=1
#SBATCH --mail-type ALL 
#SBATCH --mail-user pauljanson002@gmail.com
#SBATCH --signal=SIGUSR1@600 

source bin/narval/setup.sh

srun --cpu-bind=cores --ntasks $SLURM_NNODES --tasks-per-node=1 bash bin/narval/install_env.sh

source $SLURM_TMPDIR/env/bin/activate


export NCCL_SOCKET_FAMILY=AF_INET
export MASTER_ADDR=$(hostname -i | awk '{print $1}')
export MASTER_PORT=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))

echo "Master node IP: $MASTER_ADDR"
echo "Master port: $MASTER_PORT"
echo "Number of nodes: $SLURM_JOB_NUM_NODES"


srun --cpu-bind=cores python test_distributed.py
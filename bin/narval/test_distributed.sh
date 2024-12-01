#!/bin/bash
#SBATCH -A def-stpopa
#SBATCH -J mae_pretraining
#SBATCH -o /home/janson2/scratch/slurm/%j.out
#SBATCH -e /home/janson2/scratch/slurm/%j.err
#SBATCH -t 1:00:00
#SBATCH --mem-per-cpu=4G
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=8
#SBATCH --gpus=8
#SBATCH --mail-type ALL 
#SBATCH --mail-user pauljanson002@gmail.com
#SBATCH --signal=SIGUSR1@600 

source bin/narval/setup.sh

srun --cpu-bind=cores --ntasks $SLURM_NNODES --tasks-per-node=1 bash bin/narval/install_env.sh

source $SLURM_TMPDIR/env/bin/activate

srun --cpu-bind=cores python test_distributed.py
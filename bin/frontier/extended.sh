#!/bin/bash
#SBATCH -A bif151
#SBATCH -J mae_pretraining
#SBATCH -o /lustre/orion/bif151/scratch/pauljanson002/slurm/%j.out
#SBATCH -e /lustre/orion/bif151/scratch/pauljanson002/slurm/%j.err
#SBATCH -t 24:00:00
#SBATCH -p extended
#SBATCH -N 2
#SBATCH --cpus-per-task 7
#SBATCH --ntasks 16
#SBATCH --mail-type FAIL 
#SBATCH --mail-user pauljanson002@gmail.com
#SBATCH --signal=SIGUSR1@600 


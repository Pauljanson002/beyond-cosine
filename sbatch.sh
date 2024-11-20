#!/bin/bash
#SBATCH -A bif151
#SBATCH -J very_important_job
#SBATCH -o /ccs/home/pauljanson002/slurm/job.out
#SBATCH -t 2:00:00
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --cpus-per-task 4
#SBATCH --ntasks 8
#SBATCH --mail-type BEGIN,END,FAIL  
#SBATCH --mail-user pauljanson002@gmail.com
#SBATCH --signal=SIGUSR1@600 



## Keep the job alive so you can reconnect to it later
tail -f /dev/null
#

#!/bin/bash
#SBATCH -A bif151
#SBATCH -J all_jobs_completed
#SBATCH -o /tmp/%j.out
#SBATCH -e /tmp/%j.err
#SBATCH -t 0:10:00
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --mail-type ALL 
#SBATCH --mail-user pauljanson002@gmail.com

echo "All jobs completed"

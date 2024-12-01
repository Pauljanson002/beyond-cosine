#!/bin/bash
#SBATCH -A def-stpopa
#SBATCH -J all_jobs_completed
#SBATCH -o /tmp/%j.out
#SBATCH -e /tmp/%j.err
#SBATCH -t 00:10:00
#SBATCH --mail-type ALL 
#SBATCH --mail-user pauljanson002@gmail.com

# Exit immediately if a command exits with a non-zero status

echo "All jobs completed"
# Define job script and number of tasks
JOB_SCRIPT="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/batch.sh"
ARRAY_SIZE=10  # Number of tasks

# Initial submission (first task in the array)
JOB_ID=2725645

# Submit the remaining tasks with dependencies
for TASK_ID in $(seq 2 $ARRAY_SIZE); do
    JOB_ID=$(sbatch --dependency=afterok:${JOB_ID} --job-name=mae_task_${TASK_ID} ${JOB_SCRIPT} | awk '{print $4}')
done

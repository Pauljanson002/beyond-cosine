# Define job script and number of tasks
JOB_SCRIPT="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/batch_linprobe.sh"
ARRAY_SIZE=5  # Number of tasks
# Convert comma-separated string to array
prefixes=("inf_sqrt" "inf_cos" "bl2")

# Loop through each prefix
for prefix in "${prefixes[@]}"; do
    echo "Submitting jobs for prefix: $prefix"
    # Initial submission for this prefix
    JOB_ID=$(sbatch --job-name=${prefix}_1 ${JOB_SCRIPT} ${prefix} | awk '{print $4}')
    echo "Submitted job ${prefix}_1 with JOB_ID: $JOB_ID"

    # Submit remaining tasks with dependencies
    for TASK_ID in $(seq 2 $ARRAY_SIZE); do
        JOB_ID=$(sbatch --dependency=afterany:${JOB_ID} --job-name=${prefix}_${TASK_ID} ${JOB_SCRIPT} ${prefix} | awk '{print $4}')
        echo "Submitted job ${prefix}_${TASK_ID} with JOB_ID: $JOB_ID"
    done
done
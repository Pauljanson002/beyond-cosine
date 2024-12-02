# Define job script and number of tasks
JOB_SCRIPT="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/batch.sh"
ARRAY_SIZE=4 # Number of tasks
# Convert comma-separated string to array
prefixes=("inf_sqrt")
constant_lr_ratios=("0.5" "0.75" "0.25")
cooldown_ratios=("0.3" "0.4" "0.5")
task_id=1

# Loop through each prefix
for prefix in "${prefixes[@]}"; do
    echo "Submitting jobs for prefix: $prefix"
    # Loop through each constant_lr_ratio
    for constant_lr_ratio in "${constant_lr_ratios[@]}"; do
        # Loop through each cooldown_ratio
        for cooldown_ratio in "${cooldown_ratios[@]}"; do
            echo "Submitting jobs for constant_lr_ratio: $constant_lr_ratio and cooldown_ratio: $cooldown_ratio task_id: $task_id"
            # Initial submission for this combination
            JOB_ID=$(sbatch --job-name=${prefix}_1 ${JOB_SCRIPT} ${prefix} ${cooldown_ratio} ${constant_lr_ratio} ${task_id} | awk '{print $4}')
            echo "Submitted job ${prefix}_1 with JOB_ID: $JOB_ID"

            # Submit remaining tasks with dependencies
            for TASK_ID in $(seq 2 $ARRAY_SIZE); do
                JOB_ID=$(sbatch --dependency=afterany:${JOB_ID} --job-name=${prefix}_${TASK_ID} ${JOB_SCRIPT} ${prefix} ${cooldown_ratio} ${constant_lr_ratio} ${task_id} | awk '{print $4}')
                echo "Submitted job ${prefix}_${TASK_ID} with JOB_ID: $JOB_ID"
            done
        done
    done
done
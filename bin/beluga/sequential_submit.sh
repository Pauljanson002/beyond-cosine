# Define job script and number of tasks
JOB_SCRIPT="/home/janson2/mae/bin/beluga/batch_linprobe.sh"
ARRAY_SIZE=10
# Convert comma-separated string to array
prefixes=("inf_sqrt")
constant_lr_ratios=("0.5" "0.75" "0.25")
cooldown_ratios=("0.3" "0.4" "0.5")
account=rrg-eugenium
# Loop through each prefix
for prefix in "${prefixes[@]}"; do
    echo "Submitting jobs for prefix: $prefix"
    # Loop through each constant_lr_ratio
    for constant_lr_ratio in "${constant_lr_ratios[@]}"; do
        # Loop through each cooldown_ratio
        for cooldown_ratio in "${cooldown_ratios[@]}"; do
            echo "Submitting jobs for constant_lr_ratio: $constant_lr_ratio and cooldown_ratio: $cooldown_ratio"
            # Initial submission for thsis combination
            JOB_ID=$(sbatch -A ${account} --job-name=${prefix}_clrr${constant_lr_ratio}_cdr${cooldown_ratio} ${JOB_SCRIPT} ${prefix} ${cooldown_ratio} ${constant_lr_ratio} | awk '{print $4}')
            echo "Submitted job ${prefix}_1 with JOB_ID: $JOB_ID"

            for TASK_ID in $(seq 2 $ARRAY_SIZE); do
                JOB_ID=$(sbatch -A ${account} --dependency=afterany:${JOB_ID} --job-name=${prefix}_${TASK_ID} ${JOB_SCRIPT} ${prefix} ${cooldown_ratio} ${constant_lr_ratio} | awk '{print $4}')
                echo "Submitted job ${prefix}_${TASK_ID} with JOB_ID: $JOB_ID"
            done
        done
    done
done
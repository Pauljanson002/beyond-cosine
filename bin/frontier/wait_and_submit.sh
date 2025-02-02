#!/bin/bash

# Define job script and number of tasks
JOB_SCRIPT="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/batch_linprobe.sh"
ARRAY_SIZE=6 # Number of tasks
MAX_JOBS=100 # Maximum number of jobs allowed
WAIT_TIME=10800 # 3 hours in seconds

# Function to get current number of running/pending jobs
get_job_count() {
    squeue -u $USER -h | wc -l
}

# Function to wait until enough job slots are available
wait_for_slots() {
    local slots_needed=$1
    while true; do
        current_jobs=$(get_job_count)
        slots_available=$((MAX_JOBS - current_jobs))
        if [ $slots_available -ge $slots_needed ]; then
            break
        fi
        echo "Need $slots_needed slots, but only $slots_available available. Waiting for $WAIT_TIME seconds..."
        sleep $WAIT_TIME
    done
}

prefixes=("inf_cos" "inf_sqrt" "bl2")
constant_lr_ratios=("0.25")
cooldown_ratios=("0.3" "0.5")
task_ids=(0 1 2)
checkpoint_id=2

# Loop through each combination
for prefix in "${prefixes[@]}"; do
    echo "Processing prefix: $prefix"
    
    for task_id in "${task_ids[@]}"; do
        if [[ "$prefix" == "bl2" ]]; then
            # For bl2, use default values
            echo "Starting combination for bl2 - task_id: $task_id"
            wait_for_slots $ARRAY_SIZE
            
            JOB_ID=$(sbatch --job-name=${prefix}_1 ${JOB_SCRIPT} ${prefix} "0.0" "0.0" ${task_id} ${checkpoint_id} | awk '{print $4}')
            echo "Submitted job ${prefix}_1 with JOB_ID: $JOB_ID"

            for TASK_ID in $(seq 2 $ARRAY_SIZE); do
                JOB_ID=$(sbatch --dependency=afterany:${JOB_ID} --job-name=${prefix}_${TASK_ID} ${JOB_SCRIPT} ${prefix} "0.0" "0.0" ${task_id} ${checkpoint_id} | awk '{print $4}')
                echo "Submitted job ${prefix}_${TASK_ID} with JOB_ID: $JOB_ID"
            done
        else
            # For other prefixes, loop through all combinations
            for constant_lr_ratio in "${constant_lr_ratios[@]}"; do
                for cooldown_ratio in "${cooldown_ratios[@]}"; do
                    echo "Starting combination - constant_lr_ratio: $constant_lr_ratio, cooldown_ratio: $cooldown_ratio, task_id: $task_id"
                    wait_for_slots $ARRAY_SIZE
                    
                    JOB_ID=$(sbatch --job-name=${prefix}_1 ${JOB_SCRIPT} ${prefix} ${cooldown_ratio} ${constant_lr_ratio} ${task_id} ${checkpoint_id} | awk '{print $4}')
                    echo "Submitted job ${prefix}_1 with JOB_ID: $JOB_ID"

                    for TASK_ID in $(seq 2 $ARRAY_SIZE); do
                        JOB_ID=$(sbatch --dependency=afterany:${JOB_ID} --job-name=${prefix}_${TASK_ID} ${JOB_SCRIPT} ${prefix} ${cooldown_ratio} ${constant_lr_ratio} ${task_id} ${checkpoint_id} | awk '{print $4}')
                        echo "Submitted job ${prefix}_${TASK_ID} with JOB_ID: $JOB_ID"
                    done
                done
            done
        fi
    done
done

# Wait for all jobs to complete
while squeue -u $USER | grep -q -e " R " -e " PD "; do
    echo "Waiting for all jobs to complete...";
    sleep 3600;
done
bash /lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/sync_wandb.sh
sbatch /lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/notification.sh
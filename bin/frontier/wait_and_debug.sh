#!/bin/bash

# Define job script and number of tasks
JOB_SCRIPT="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/debug.sh"
ARRAY_SIZE=10 # Number of tasks
MAX_JOBS=1 # Maximum number of jobs allowed
WAIT_TIME=8000 # 3 hours in seconds

# Function to get current number of running/pending jobs
get_job_count() {
    squeue -u $USER -h -p debug | wc -l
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

# prefixes=("no_buf_inf_cos" "no_buf_inf_sqrt" "no_buf_bl2")
prefixes=("no_buf_bl2")
constant_lr_ratios=("0.25")
cooldown_ratios=("0.3")
task_ids=(0 1 2)

# Loop through each task_id first
for task_id in "${task_ids[@]}"; do
    echo "Processing task_id: $task_id"
    
    for prefix in "${prefixes[@]}"; do
        if [[ "$prefix" == *"bl2"* ]]; then
            # For bl2, use default values
            exp_key="${prefix}_bl2"
            
            wait_for_slots 1
            for TASK_ID in $(seq 2 $ARRAY_SIZE); do
                wait_for_slots 1
                echo "Submitting job ${prefix}_${task_id}_${TASK_ID}"
                JOB_ID=$(sbatch --job-name=${prefix}_${task_id}_${TASK_ID} ${JOB_SCRIPT} ${prefix} "0.0" "0.0" ${task_id} | awk '{print $4}')
                echo "Submitted job ${prefix}_${task_id}_${TASK_ID} with JOB_ID: $JOB_ID"
            done     
        else
            # For other prefixes, loop through all combinations
            for constant_lr_ratio in "${constant_lr_ratios[@]}"; do
                for cooldown_ratio in "${cooldown_ratios[@]}"; do
                    exp_key="${prefix}_${constant_lr_ratio}_${cooldown_ratio}"
                    
                    echo "Starting combination - prefix: $prefix, constant_lr_ratio: $constant_lr_ratio, cooldown_ratio: $cooldown_ratio"
                    wait_for_slots 1
                    
                    for TASK_ID in $(seq 2 $ARRAY_SIZE); do
                        wait_for_slots 1
                        echo "Submitting job ${prefix}_${task_id}_${TASK_ID}"
                        JOB_ID=$(sbatch --job-name=${prefix}_${task_id}_${TASK_ID} ${JOB_SCRIPT} ${prefix} ${cooldown_ratio} ${constant_lr_ratio} ${task_id} | awk '{print $4}')
                        echo "Submitted job ${prefix}_${task_id}_${TASK_ID} with JOB_ID: $JOB_ID"
                    done
                    
                done
            done
        fi
    done
done

print("Finished submitting jobs")
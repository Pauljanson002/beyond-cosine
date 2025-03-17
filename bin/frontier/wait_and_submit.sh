#!/bin/bash

# Define job script and number of tasks
JOB_SCRIPT="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/batch.sh"
ARRAY_SIZE=10 # Number of tasks
MAX_JOBS=100 # Maximum number of jobs allowed
WAIT_TIME=8000 # 3 hours in seconds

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

# prefixes=("no_buf_inf_cos" "no_buf_inf_sqrt" "no_buf_bl2")
prefixes=("buf_inf_cos" "buf_bl2")
constant_lr_ratios=("0.75" "0.25")
cooldown_ratios=("0.3" "0.6")
task_ids=(0 1 2)

# Add this function to track jobs for each experiment combination
declare -A LAST_JOB_IDS  # Associative array to store last job ID for each experiment/task combo
# Loop through each task_id first
for task_id in "${task_ids[@]}"; do
    echo "Processing task_id: $task_id"
    
    for prefix in "${prefixes[@]}"; do
        if [[ "$prefix" == *"bl2"* ]]; then
            # For bl2, use default values
            exp_key="${prefix}_bl2"
            
            # Check if previous task exists and add dependency
            dependency=""
            prev_task_key="${exp_key}_$((task_id-1))"
            if [ $task_id -gt 0 ] && [ -n "${LAST_JOB_IDS[$prev_task_key]}" ]; then
                dependency="--dependency=afterany:${LAST_JOB_IDS[$prev_task_key]}"
                echo "Setting up dependency on job ${LAST_JOB_IDS[$prev_task_key]} for task $task_id"
            fi
            
            wait_for_slots $ARRAY_SIZE
            
            JOB_ID=$(sbatch $dependency --job-name=${prefix}_${task_id}_1 ${JOB_SCRIPT} ${prefix} "0.0" "0.0" ${task_id} | awk '{print $4}')
            echo "Submitted job ${prefix}_${task_id}_1 with JOB_ID: $JOB_ID and dependency: $dependency"

            for TASK_ID in $(seq 2 $ARRAY_SIZE); do
                echo "Submitting job ${prefix}_${task_id}_${TASK_ID} with dependency on JOB_ID: $JOB_ID"
                JOB_ID=$(sbatch --dependency=afterany:${JOB_ID} --job-name=${prefix}_${task_id}_${TASK_ID} ${JOB_SCRIPT} ${prefix} "0.0" "0.0" ${task_id} | awk '{print $4}')
                echo "Submitted job ${prefix}_${task_id}_${TASK_ID} with JOB_ID: $JOB_ID"
            done
            
            # Store the last job ID
            LAST_JOB_IDS[${exp_key}_${task_id}]=$JOB_ID
            
        else
            # For other prefixes, loop through all combinations
            for constant_lr_ratio in "${constant_lr_ratios[@]}"; do
                for cooldown_ratio in "${cooldown_ratios[@]}"; do
                    exp_key="${prefix}_${constant_lr_ratio}_${cooldown_ratio}"
                    
                    # Check if previous task exists and add dependency
                    dependency=""
                    prev_task_key="${exp_key}_$((task_id-1))"
                    if [ $task_id -gt 0 ] && [ -n "${LAST_JOB_IDS[$prev_task_key]}" ]; then
                        dependency="--dependency=afterany:${LAST_JOB_IDS[$prev_task_key]}"
                        echo "Setting up dependency on job ${LAST_JOB_IDS[$prev_task_key]} for task $task_id"
                    fi
                    
                    echo "Starting combination - prefix: $prefix, constant_lr_ratio: $constant_lr_ratio, cooldown_ratio: $cooldown_ratio"
                    wait_for_slots $ARRAY_SIZE
                    
                    JOB_ID=$(sbatch $dependency --job-name=${prefix}_${task_id}_1 ${JOB_SCRIPT} ${prefix} ${cooldown_ratio} ${constant_lr_ratio} ${task_id} | awk '{print $4}')
                    echo "Submitted job ${prefix}_${task_id}_1 with JOB_ID: $JOB_ID and dependency: $dependency"

                    for TASK_ID in $(seq 2 $ARRAY_SIZE); do
                        echo "Submitting job ${prefix}_${task_id}_${TASK_ID} with dependency on JOB_ID: $JOB_ID"
                        JOB_ID=$(sbatch --dependency=afterany:${JOB_ID} --job-name=${prefix}_${task_id}_${TASK_ID} ${JOB_SCRIPT} ${prefix} ${cooldown_ratio} ${constant_lr_ratio} ${task_id} | awk '{print $4}')
                        echo "Submitted job ${prefix}_${task_id}_${TASK_ID} with JOB_ID: $JOB_ID"
                    done
                    
                    # Store the last job ID
                    LAST_JOB_IDS[${exp_key}_${task_id}]=$JOB_ID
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
#!/bin/bash

# Define job script and number of tasks
JOB_SCRIPT="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/batch_linprobe.sh"
ARRAY_SIZE=5 # Number of tasks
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

prefixes=("bl2")
constant_lr_ratios=("0.0")
cooldown_ratios=("0.0")
task_id=0
ckpt_ids=(0)

# Loop through each combination
for prefix in "${prefixes[@]}"; do
    echo "Processing prefix: $prefix"
    for constant_lr_ratio in "${constant_lr_ratios[@]}"; do
        for cooldown_ratio in "${cooldown_ratios[@]}"; do
            for ckpt_id in "${ckpt_ids[@]}"; do
                echo "Starting combination - constant_lr_ratio: $constant_lr_ratio, cooldown_ratio: $cooldown_ratio, task_id: $task_id, ckpt_id: $ckpt_id"
                
                # Wait until we have enough slots for all jobs in this parameter set
                wait_for_slots $ARRAY_SIZE
                
                # Submit first job
                JOB_ID=$(sbatch --job-name=${prefix}_1 ${JOB_SCRIPT} ${prefix} ${cooldown_ratio} ${constant_lr_ratio} ${task_id} ${ckpt_id} | awk '{print $4}')
                echo "Submitted job ${prefix}_1 with JOB_ID: $JOB_ID"

                # Submit remaining jobs with dependencies immediately
                for TASK_ID in $(seq 2 $ARRAY_SIZE); do
                    JOB_ID=$(sbatch --dependency=afterany:${JOB_ID} --job-name=${prefix}_${TASK_ID} ${JOB_SCRIPT} ${prefix} ${cooldown_ratio} ${constant_lr_ratio} ${task_id} ${ckpt_id} | awk '{print $4}')
                    echo "Submitted job ${prefix}_${TASK_ID} with JOB_ID: $JOB_ID"
                done
                
                echo "Completed submitting all jobs for current parameter set"
            done
        done
    done
done
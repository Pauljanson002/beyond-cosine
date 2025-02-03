#!/bin/bash

# Define the base output directory
output_dir="output_dir"

# Define the list of log directories
dirs=(
    "no_buf_bl2-mae_vit_B16-task0-schedcosine-bs256-blr1.5e-4/"
    "no_buf_inf_cos-mae_vit_B16-task0-schedcosine_cooldown_infinite-bs256-blr1.5e-4-clrr0.25-cdr0.3/"
    "no_buf_inf_cos-mae_vit_B16-task0-schedcosine_cooldown_infinite-bs256-blr1.5e-4-clrr0.25-cdr0.5/"
    "no_buf_inf_sqrt-mae_vit_B16-task0-schedinverse_sqrt_infinite-bs256-blr1.5e-4-clrr0.25-cdr0.3/"
    "no_buf_inf_sqrt-mae_vit_B16-task0-schedinverse_sqrt_infinite-bs256-blr1.5e-4-clrr0.25-cdr0.5/"
)

# Construct the TensorBoard logdir_spec argument
logdir_spec=""
for dir in "${dirs[@]}"; do
    logdir_spec+="$(basename "$dir"):$output_dir/$dir,"
done

# Remove trailing comma
logdir_spec=${logdir_spec%,}

echo "Starting TensorBoard with logdir_spec: $logdir_spec"

# Start TensorBoard
tensorboard --logdir_spec "$logdir_spec"

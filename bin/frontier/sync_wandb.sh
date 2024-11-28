#!/bin/bash

# Array of paths
output_dir="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/output_dir"
paths=(
    "inf_cos_mae_vit_B16_task0_schedcosine_cooldown_infinite_bs256_blr1.5e-4_clrr0.25_cdr0.3"
    "inf_cos_mae_vit_B16_task0_schedcosine_cooldown_infinite_bs256_blr1.5e-4_clrr0.25_cdr0.4"
    "inf_cos_mae_vit_B16_task0_schedcosine_cooldown_infinite_bs256_blr1.5e-4_clrr0.25_cdr0.5"
    "inf_cos_mae_vit_B16_task0_schedcosine_cooldown_infinite_bs256_blr1.5e-4_clrr0.5_cdr0.3"
    "inf_cos_mae_vit_B16_task0_schedcosine_cooldown_infinite_bs256_blr1.5e-4_clrr0.5_cdr0.4"
    "inf_cos_mae_vit_B16_task0_schedcosine_cooldown_infinite_bs256_blr1.5e-4_clrr0.5_cdr0.5"
    "inf_cos_mae_vit_B16_task0_schedcosine_cooldown_infinite_bs256_blr1.5e-4_clrr0.75_cdr0.3"
    "inf_cos_mae_vit_B16_task0_schedcosine_cooldown_infinite_bs256_blr1.5e-4_clrr0.75_cdr0.4"
    "inf_cos_mae_vit_B16_task0_schedcosine_cooldown_infinite_bs256_blr1.5e-4_clrr0.75_cdr0.5"
)

for path in "${paths[@]}"; do
    full_path="$output_dir/$path"
    if [ -d "$full_path/wandb" ]; then
        echo "Found wandb folder in: $full_path"
        cd "$full_path" && wandb sync --sync-all --append
    else
        echo "No wandb folder found in: $full_path"
    fi
done
#!/bin/bash

# Array of paths
paths=(
    "/lustre/orion/bif151/scratch/pauljanson002/projects/mae/output_dir/bl2_mae_vit_B16_task1_schedcosine_bs256_blr1.5e-4"
    "/lustre/orion/bif151/scratch/pauljanson002/projects/mae/output_dir/inf_cos_mae_vit_B16_task1_schedcosine_cooldown_infinite_bs256_blr1.5e-4"
    "/lustre/orion/bif151/scratch/pauljanson002/projects/mae/output_dir/inf_sqrt_mae_vit_B16_task1_schedinverse_sqrt_infinite_bs256_blr1.5e-4"
)

for path in "${paths[@]}"; do
    if [ -d "$path/wandb" ]; then
        echo "Found wandb folder in: $path"
        cd "$path" && wandb sync --sync-all --append
    else
        echo "No wandb folder found in: $path"
    fi
done
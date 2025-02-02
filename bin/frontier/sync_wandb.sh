#!/bin/bash

# Path to the output directory
output_dir="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/output_dir"
source /lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/setup.sh
# Array of paths
paths=("$output_dir"/*)

for path in "${paths[@]}"; do
    if [ -d "$path/wandb" ]; then
        echo "Found wandb folder in: $path"
        (cd "$path" && wandb sync --sync-all --append  --include-synced --include-offline)
    else
        echo "No wandb folder found in: $path"
    fi
done

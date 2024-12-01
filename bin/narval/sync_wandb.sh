#!/bin/bash

# Path to the output directory
output_dir="$HOME/scratch/workspace/mae/outputs/"

# Array of paths
paths=("$output_dir"/*)

for path in "${paths[@]}"; do
    if [ -d "$path/wandb" ]; then
        echo "Found wandb folder in: $path"
        (cd "$path" && wandb sync --sync-all --append)
    else
        echo "No wandb folder found in: $path"
    fi
done

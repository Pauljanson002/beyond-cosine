#!/bin/bash

# Locate the site-packages folder in the current Python environment
site_packages=$(python -c "from distutils.sysconfig import get_python_lib; print(get_python_lib())")

if [[ -z "$site_packages" || ! -d "$site_packages" ]]; then
    echo "Could not locate the site-packages folder."
    exit 1
fi

# Find the timm package folder
timm_dir=$(find "$site_packages" -type d -name "timm" | head -n 1)

if [[ -z "$timm_dir" || ! -d "$timm_dir" ]]; then
    echo "timm package not found in site-packages."
    exit 1
fi

# Locate the helpers.py file
helpers_file="$timm_dir/models/layers/helpers.py"

if [[ ! -f "$helpers_file" ]]; then
    echo "helpers.py not found in $timm_dir/models/layers."
    exit 1
fi

echo "Found helpers.py at $helpers_file."

# Update the file
sed -i '/torch._six import container_abcs/c\import torch\nTORCH_MAJOR = int(torch.__version__.split(".")[0])\nTORCH_MINOR = int(torch.__version__.split(".")[1])\n\nif TORCH_MAJOR == 1 and TORCH_MINOR < 8:\n    from torch._six import container_abcs\nelse:\n    import collections.abc as container_abcs' "$helpers_file"

if [[ $? -eq 0 ]]; then
    echo "Successfully updated $helpers_file."
else
    echo "Failed to update $helpers_file."
    exit 1
fi

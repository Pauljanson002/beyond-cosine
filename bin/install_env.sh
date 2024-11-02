#! /bin/bash


if [ ! -d "./env" ]; then
    python3 -m venv ./env
    source env/bin/activate
    pip install --upgrade pip
    pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121

    pip install timm==0.3.2
    # Step 1: Get the base path of the `timm` package
    base_path=$(pip show timm | grep "Location" | awk '{print $2}')

    # Step 2: Define the target file path
    target_file="$base_path/timm/models/layers/helpers.py"

    # Step 3: Replace line 6 in `helpers.py` with the new code
    if [ -f "$target_file" ]; then
        sed -i '6c \
    import torch\n\
    TORCH_MAJOR = int(torch.__version__.split(".")[0])\n\
    TORCH_MINOR = int(torch.__version__.split(".")[1])\n\
    \n\
    if TORCH_MAJOR == 1 and TORCH_MINOR < 8:\n\
        from torch._six import container_abcs\n\
    else:\n\
        import collections.abc as container_abcs' "$target_file"
        echo "Line 6 in $target_file has been replaced."
    else
        echo "File $target_file not found."
    fi

    pip install tensorboard==2.18.0
    pip install wandb==0.18.5
    pip install matplotlib==3.9.2
else
    source env/bin/activate
fi




# Beyond cosine decay for -  MAE Continual Learning for Multi-Task Vision



A Masked Autoencoder (MAE) implementation with continual learning support for sequential multi-task vision learning. This project extends Meta's original MAE architecture with custom modifications for memory-efficient continual learning across multiple image datasets.

## Overview

This codebase implements a sophisticated continual learning framework that enables sequential training across different vision tasks while maintaining knowledge from previous tasks through a memory buffer mechanism and infinite learning rate schedule. The system supports multiple datasets and task-specific evaluation strategies.

### Key Features

- **Continual Learning Framework**: Sequential task training with configurable replay buffer for knowledge retention
- **Multi-Dataset Support**: Pre-configured support for 4 vision tasks (ImageNet, Places365, FireRisk, MRI)
- **Masked Autoencoding**: Self-supervised pre-training with flexible masking ratios
- **Infinite learning rate Scheduling**: infinite learning rate scheduling with multiple decay strategies
- **Distributed Training**: Multi-GPU support via PyTorch Distributed Data Parallel
- **Comprehensive Logging**: Weights & Biases, TensorBoard, and JSON logging support
- **SLURM Integration**: Graceful shutdown handling for HPC environments

## Project Structure

```
mae/
├── main_pretrain.py              # Main pre-training entry point with continual learning
├── main_linprobe.py              # Linear probing evaluation script
├── models_mae.py                 # MAE model architecture
├── models_vit.py                 # Vision Transformer models for evaluation
├── engine_pretrain.py            # Pre-training loop
├── engine_finetune.py            # Evaluation/fine-tuning engine
├── logger.py                     # Unified logging system
├── bin/
│   ├── run.sh                    # Single-GPU training script
│   ├── run_distributed.sh        # Multi-GPU distributed training
│   └── install_env.sh            # Environment setup
└── util/
    ├── task_datasets.py          # Multi-dataset loader (4 tasks)
    ├── task_dataset_manager.py   # Dataset management for continual learning
    ├── sampler.py                # Custom continual learning samplers
    ├── lr_infinite.py            # Advanced LR scheduling for continual learning
    ├── lr_sched.py               # Learning rate scheduling
    ├── misc.py                   # Distributed training utilities
    ├── signal_handling.py        # Graceful shutdown on SLURM signals
    ├── pos_embed.py              # 2D sinusoidal position embeddings
    ├── lars.py                   # LARS optimizer
    └── crop.py                   # Custom data augmentation
```

## Installation

### Prerequisites

- Python 3.7+
- CUDA 12.1 compatible GPU
- Virtual environment support

### Setup

Run the automated installation script:

```bash
bash bin/install_env.sh
```

This will:
1. Create a Python virtual environment in `./env`
2. Install PyTorch 2.4.0 with CUDA 12.1 support
3. Install timm 0.3.2 with compatibility patches
4. Install additional dependencies (tensorboard, wandb, matplotlib)

### Manual Installation

```bash
python3 -m venv ./env
source env/bin/activate
pip install --upgrade pip
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install timm==0.3.2
pip install tensorboard==2.18.0
pip install wandb==0.18.5
pip install matplotlib==3.9.2
pip install datasets
```

**Note**: timm 0.3.2 requires a compatibility patch for PyTorch 2.x. The install script handles this automatically.

## Usage

### Pre-training

#### Single GPU

```bash
bash bin/run.sh
```

#### Multi-GPU (Distributed)

```bash
bash bin/run_distributed.sh
```

#### Custom Training

```bash
python main_pretrain.py \
    --task_id 0 \
    --batch_size 64 \
    --epochs 100 \
    --mask_ratio 0.75 \
    --reduction_factor 0.05 \
    --lr_scheduler cosine_cooldown_infinite \
    --output_dir ./output_dir
```

### Linear Probe Evaluation

```bash
python main_linprobe.py \
    --task_id 0 \
    --batch_size 512 \
    --epochs 90 \
    --finetune /path/to/checkpoint.pth \
    --output_dir ./linprobe_output
```

## Supported Tasks

The framework supports 4 pre-configured vision tasks:

| Task ID | Dataset | Classes | Loss Function | Description |
|---------|---------|---------|---------------|-------------|
| 0 | ImageNet | 1000 | CrossEntropy | Object classification |
| 1 | Places365 | 365 | CrossEntropy | Scene classification |
| 2 | FireRisk | 7 | CrossEntropy | Fire risk assessment |
| 3 | MRI | 4 | BCE | Multi-label medical imaging |

### Dataset Requirements

Set the `DATA_PATH` environment variable to point to your dataset root:

```bash
export DATA_PATH=/path/to/datasets
```

Expected structure:
- Task 0 (ImageNet): `$DATA_PATH/imagenet/train`, `$DATA_PATH/imagenet/val`
- Task 1 (Places365): `$DATA_PATH/places365/train`, `$DATA_PATH/places365/val`
- Task 2 (FireRisk): Loaded via HuggingFace datasets (`varun-v-rao/FireRisk`)
- Task 3 (MRI): `/lustre/orion/bif151/world-shared/mri_data_isaac_nafi/`

## Key Parameters

### Pre-training

- `--task_id`: Which task to train on (0-3)
- `--epochs`: Number of training epochs (default: 400)
- `--batch_size`: Batch size per GPU (default: 64)
- `--mask_ratio`: Masking percentage for MAE (default: 0.75)
- `--reduction_factor`: Buffer size for previous tasks (default: 0.05 = 5%)
- `--lr_scheduler`: Learning rate schedule ('cosine', 'inverse_sqrt_infinite', 'cosine_cooldown_infinite')
- `--blr`: Base learning rate (default: 1.5e-4)
- `--warmup_epochs`: Warmup epochs (default: 40)

### Continual Learning

- **Buffer Strategy**: Use `--reduction_factor` to control memory buffer size
  - `0.0`: No buffer (catastrophic forgetting)
  - `0.05`: 5% of previous tasks (default, memory efficient)
  - `1.0`: Full buffer (no forgetting, high memory)

### Learning Rate Scheduling

Three advanced schedulers for continual learning:

1. **cosine**: Standard cosine annealing with warmup
2. **inverse_sqrt_infinite**: Inverse sqrt decay during cooldown phase
3. **cosine_cooldown_infinite**: Cosine-shaped transition with constant + exponential phases

## Model Architecture

### MAE Encoder-Decoder

- **Encoder**: Vision Transformer with random patch masking
- **Decoder**: Lightweight transformer for patch reconstruction
- **Loss**: MSE between reconstructed and original patches (masked only)

### Supported Model Sizes

- **mae_vit_tiny_patch16**: 6 layers, 192 dim, 3 heads
- **mae_vit_base_patch16**: 12 layers, 768 dim, 12 heads
- **mae_vit_large_patch16**: 24 layers, 1024 dim, 16 heads
- **mae_vit_huge_patch14**: 32 layers, 1280 dim, 16 heads

## Logging and Monitoring

The framework supports three logging backends:

1. **Weights & Biases**: Online experiment tracking
   - Set `WANDB_MODE=offline` for offline logging
   - Resume support via wandb ID persistence

2. **TensorBoard**: Local visualization
   ```bash
   tensorboard --logdir ./output_dir
   ```

3. **JSON Logs**: Archival format saved to `log.txt`

## Distributed Training

Multi-GPU training uses PyTorch DDP:

```bash
# Automatic setup via torchrun
torchrun --nproc_per_node=4 main_pretrain.py [args]

# Manual setup
WORLD_SIZE=4 RANK=0 python main_pretrain.py [args]
```

Features:
- Synchronized metrics across processes
- Gradient accumulation support
- Per-iteration LR scheduling
- Graceful SLURM signal handling (SIGUSR1)

## Checkpointing

Checkpoints are saved to `--output_dir`:

- `checkpoint-{epoch}.pth`: Regular epoch checkpoints
- `checkpoint-before-annealing.pth`: Saved at phase transitions
- Latest checkpoint automatically resumed on restart

Checkpoint contents:
- Model state dict
- Optimizer state dict
- Learning rate scheduler state
- Training epoch
- Scaler state (for mixed precision)

## Advanced Features

### Custom Samplers

- **ContinualSampler**: Cycles through current task samples and interleaves previous task samples
- **DistributedContinualSampler**: Multi-GPU version with rank-based sample distribution

### Task-Specific Evaluation

- Tasks 0-2: Standard classification accuracy
- Task 3 (MRI): Multi-label with sigmoid + 0.5 threshold

### Signal Handling

Graceful shutdown on SLURM preemption signals:
- Saves checkpoint before termination
- Allows automatic resume on restart

## Examples

### Sequential Task Training

```bash
# Task 0 (ImageNet)
python main_pretrain.py --task_id 0 --epochs 100 --output_dir ./output_task0

# Task 1 (Places365) with 5% ImageNet buffer
python main_pretrain.py --task_id 1 --epochs 100 --reduction_factor 0.05 \
    --finetune ./output_task0/checkpoint-99.pth --output_dir ./output_task1

# Task 2 (FireRisk) with 5% buffer from tasks 0-1
python main_pretrain.py --task_id 2 --epochs 100 --reduction_factor 0.05 \
    --finetune ./output_task1/checkpoint-99.pth --output_dir ./output_task2
```

### Linear Probe on All Tasks

```bash
# Evaluate on each task
for task_id in 0 1 2 3; do
    python main_linprobe.py --task_id $task_id \
        --finetune ./output_final/checkpoint-99.pth \
        --output_dir ./linprobe_task${task_id}
done
```

## Citation



```bibtex
@article{singh2025beyond,
  title={Beyond Cosine Decay: On the effectiveness of Infinite Learning Rate Schedule for Continual Pre-training},
  author={Singh, Vaibhav and Janson, Paul and Mehrbod, Paria and Ibrahim, Adam and Rish, Irina and Belilovsky, Eugene and Th{\'e}rien, Benjamin},
  journal={Fourth Conference on Lifelong Learning Agents - CoLLAs 2025},
  year={2025}
}
```

## License

This source code is licensed under the license found in Meta's original MAE repository.

## Contributing

Currently on the `beyond-cosine` branch with active development. Main branch is `master`.

## Acknowledgments

- Meta AI Research for the original MAE implementation
- References to DeiT and BEiT architectures
- HuggingFace datasets library for FireRisk dataset access

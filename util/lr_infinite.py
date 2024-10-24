import math
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import os
def infinite_lr(
    current_iter: int,
    total_iters: int,
    current_epoch: int,
    total_epochs: int,
    current_task: int,
    warmup_ratio: float = 0.05,
    cooldown_ratio: float = 0.15,
    constant_ratio: float = 0.80,
    start_lr: float = 1e-3,
    constant_lr: float = 1e-4,
    min_lr: float = 1e-5,
    decay_style: str = "inverst_sqrt_infinite",
    timescale: float = 10,
) -> Tuple[float, int]:

    # Calculate total iterations across all epochs
    total_iterations = total_iters * total_epochs
    actual_current_iter = current_epoch * total_iters + current_iter
    # Calculate iterations for each phase
    if current_task == 0:
        warmup_iters = int(total_iterations * warmup_ratio)
        cooldown_iters = int(total_iterations * cooldown_ratio)
        constant_iters = int(total_iterations * constant_ratio)
        decay_iters = total_iterations - constant_iters
    else:
        warmup_iters = 0
        cooldown_iters = 0
        constant_iters = int(total_iterations * constant_ratio)
        decay_iters = total_iterations - constant_iters

    # Calculate learning rate
    if current_task == 0:
        if actual_current_iter <= warmup_iters:
            # Warmup phase (only for the first task)
            lr =  (actual_current_iter / warmup_iters) * start_lr
        elif actual_current_iter <= cooldown_iters:
            # Cooldown phase
            cooldown_progress = (actual_current_iter-warmup_iters ) / (cooldown_iters-warmup_iters)
            if decay_style == "constant_infinite":
                lr = start_lr - ((start_lr - constant_lr) * cooldown_progress)
            elif decay_style == "inverse_sqrt_infinite":

                def inv_f(t):
                    return (1 / math.sqrt(1 + (timescale * t))) - 1

                lr = start_lr + (
                    (constant_lr - start_lr) / inv_f(1) * inv_f(cooldown_progress)
                )
            elif decay_style == "cosine_cooldown_infinite":
                lr = constant_lr + (
                    (start_lr - constant_lr)
                    / 2.0
                    * (math.cos(math.pi * cooldown_progress) + 1)
                )
            else:
                raise NotImplementedError(f"Decay style {decay_style} not implemented")
        elif actual_current_iter <= constant_iters:
            # Constant phase
            lr = constant_lr
        else:
            # Decay phase
            decay_iter = (
                actual_current_iter - constant_iters
            )
            exp_factor = -math.log(min_lr/constant_lr) / (total_iterations-constant_iters)
            lr = constant_lr * math.exp(-1 * exp_factor * decay_iter)
    else:
        # For tasks after the first one: only constant and decay phases
        if actual_current_iter <= constant_iters:
            lr = constant_lr
        else:
            decay_iter = (
                actual_current_iter - warmup_iters - cooldown_iters - constant_iters
            )
            exp_factor = math.log(constant_lr / min_lr) / decay_iters
            lr = constant_lr * math.exp(-exp_factor * decay_iter)

    return lr


def plot_lr_across_tasks(
    infinite_lr_func, num_tasks, total_iters, total_epochs, output_dir, **lr_params
):
    lr_values = []
    task_values = []
    epoch_iter_values = []

    for task in range(num_tasks):
        for epoch in range(total_epochs):
            for iter in range(total_iters):
                lr, _ = infinite_lr_func(
                    current_iter=iter,
                    total_iters=total_iters,
                    current_epoch=epoch,
                    total_epochs=total_epochs,
                    current_task=task,
                    **lr_params,
                )
                lr_values.append(lr)
                task_values.append(task)
                epoch_iter_values.append(
                    task * total_epochs * total_iters + epoch * total_iters + iter
                )

    plt.figure(figsize=(15, 8))
    plt.plot(epoch_iter_values, lr_values)
    plt.yscale("log")
    plt.xlabel("Total Iterations")
    plt.ylabel("Learning Rate (log scale)")
    plt.title("Learning Rate Change Across Tasks, Epochs, and Iterations")

    # Add vertical lines to separate tasks
    task_change_iters = np.arange(1, num_tasks) * (total_epochs * total_iters)
    for iter in task_change_iters:
        plt.axvline(x=iter, color="r", linestyle="--")

    # Add task labels
    for i in range(num_tasks):
        task_middle = (i + 0.5) * (total_epochs * total_iters)
        plt.text(task_middle, plt.ylim()[0], f"Task {i}", horizontalalignment="center")

    # Add epoch markers for the first task
    for epoch in range(1, total_epochs):
        epoch_iter = epoch * total_iters
        plt.axvline(x=epoch_iter, color="g", linestyle=":", alpha=0.5)
        plt.text(
            epoch_iter,
            plt.ylim()[1],
            f"Epoch {epoch}",
            horizontalalignment="center",
            verticalalignment="top",
            rotation=90,
        )

    plt.grid(True)
    plt.tight_layout()

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Save the plot as a PNG file
    output_file = os.path.join(output_dir, "lr_visualization.png")
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Learning rate visualization saved to: {output_file}")

if __name__ == "__main__":
    # Example usage
    num_tasks = 3
    total_iters = 1000
    total_epochs = 10
    output_dir = "output"  # Directory where the plot will be saved

    lr_params = {
        "warmup_ratio": 0.10,
        "cooldown_ratio": 0.30,
        "constant_ratio": 0.80,
        "start_lr": 1e-3,
        "constant_lr": 1e-4,
        "min_lr": 1e-5,
        "decay_style": "inverse_sqrt_infinite",
        "timescale": 10,
    }

    plot_lr_across_tasks(
        infinite_lr, num_tasks, total_iters, total_epochs, output_dir, **lr_params
    )

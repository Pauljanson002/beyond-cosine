import random
import torch
import torch.distributed as dist
import math
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from itertools import cycle
from sampler import (
    DistributedContinualSampler,
)  # Assuming the DistributedContinualSampler is in sampler.py
from torch.multiprocessing import Process

import os
# Example dataset class for testing
class DummyDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], idx


def init_process(local_rank, world_size, dataset):
    try:
        print(f"[Rank {local_rank}] Starting initialization...", flush=True)

        # Initialize the distributed environment
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")

        print(f"[Rank {local_rank}] Process group initialized", flush=True)

        # Create sampler and dataloader
        sampler = DistributedContinualSampler(
            dataset, num_replicas=world_size, rank=local_rank
        )
        dataloader = DataLoader(dataset, batch_size=2, sampler=sampler)

        print(f"[Rank {local_rank}] DataLoader created", flush=True)
        print(
            f"[Rank {local_rank}] Number of samples in sampler: {len(sampler)}",
            flush=True,
        )

        # Print first few batches
        for i, (data, indices) in enumerate(dataloader):
            print(
                f"[Rank {local_rank}] Batch {i}: Data={data.tolist()}, Indices={indices.tolist()}",
                flush=True,
            )
            if i >= 2:  # Print first 3 batches only
                break

        print(f"[Rank {local_rank}] Finished processing batches", flush=True)

    except Exception as e:
        print(f"[Rank {local_rank}] Error occurred: {str(e)}", flush=True)
        raise e
    finally:
        # Clean up
        if dist.is_initialized():
            dist.destroy_process_group()
            print(f"[Rank {local_rank}] Process group destroyed", flush=True)


def main():
    # Get local rank from environment (set by torch.distributed.run)
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    print(f"Starting process with rank {local_rank} out of {world_size}", flush=True)

    # Create example datasets
    dataset1 = DummyDataset(torch.tensor([0, 1, 2]))  # Task 1
    dataset2 = DummyDataset(torch.tensor([10, 11, 12]))  # Task 2
    dataset3 = DummyDataset(torch.tensor([20, 21, 22]))  # Task 3 (current task)

    # Combine into ConcatDataset
    combined_dataset = ConcatDataset([dataset1, dataset2, dataset3])

    # Initialize the process
    init_process(local_rank, world_size, combined_dataset)


if __name__ == "__main__":
    print("Script starting...", flush=True)
    main()

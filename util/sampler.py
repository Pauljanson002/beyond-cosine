
import torch
from torch.utils.data import ConcatDataset, Subset
from torchvision import datasets, transforms
import random
import numpy as np
from itertools import cycle
import math
import sys
import os
sys.path.append(os.getcwd())
class ContinualSampler(torch.utils.data.Sampler):
    def __init__(self, dataset):
        if not isinstance(dataset, ConcatDataset):
            raise ValueError("Dataset must be a ConcatDataset")
        self.dataset = dataset
        self.task_id = len(dataset.datasets) - 1
        self.n_tasks = len(dataset.datasets)

        self.dataset_sizes = [len(d) for d in dataset.datasets]
        self.cumulative_sizes = dataset.cumulative_sizes
        self.task_samples = []
        self.previous_samples = []
        for i in range(self.n_tasks):
            if i == self.task_id:
                self.task_samples.extend(
                    range(
                        self.cumulative_sizes[i - 1] if i > 0 else 0,
                        self.cumulative_sizes[i],
                    )
                )
            elif i < self.task_id:
                self.previous_samples.extend(
                    range(
                        self.cumulative_sizes[i - 1] if i > 0 else 0,
                        self.cumulative_sizes[i],
                    )
                )

        random.shuffle(self.task_samples)
        random.shuffle(self.previous_samples)

    def __iter__(self):
        task_cycle = cycle(self.task_samples)
        previous_cycle = cycle(self.previous_samples)

        for _ in range(len(self)):
            yield next(task_cycle)
            if self.task_id > 0:  # Only yield from previous if there are previous tasks
                yield next(previous_cycle)

    def __len__(self):
        return (
            len(self.task_samples) * 2 if self.task_id > 0 else len(self.task_samples)
        )


class DistributedContinualSampler(torch.utils.data.Sampler):
    #! Work in Progress not tested yet ***************************************
    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True, seed=0):
        if not isinstance(dataset, ConcatDataset):
            raise ValueError("Dataset must be a ConcatDataset")

        if num_replicas is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = torch.distributed.get_world_size()
        if rank is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = torch.distributed.get_rank()

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.shuffle = shuffle
        self.seed = seed

        self.task_id = len(dataset.datasets) - 1
        self.n_tasks = len(dataset.datasets)
        #TODO Check if this is correct
        self.cumulative_sizes = dataset.cumulative_sizes

        self.task_samples = []
        self.previous_samples = []
        for i in range(self.n_tasks):
            if i == self.task_id:
                self.task_samples.extend(
                    range(
                        self.cumulative_sizes[i - 1] if i > 0 else 0,
                        self.cumulative_sizes[i],
                    )
                )
            elif i < self.task_id:
                self.previous_samples.extend(
                    range(
                        self.cumulative_sizes[i - 1] if i > 0 else 0,
                        self.cumulative_sizes[i],
                    )
                )

        self.num_samples = math.ceil(len(self.task_samples) / self.num_replicas) * 2
        self.total_size = self.num_samples
        self.num_task_samples = math.ceil(len(self.task_samples) / self.num_replicas)
        self.num_prev_samples = (
            math.ceil(len(self.previous_samples) / self.num_replicas)
            if self.task_id > 0
            else 0
        )

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            task_indices = torch.randperm(len(self.task_samples), generator=g).tolist()
            if self.task_id > 0:
                prev_indices = torch.randperm(
                    len(self.previous_samples), generator=g
                ).tolist()
        else:
            task_indices = list(range(len(self.task_samples)))
            if self.task_id > 0:
                prev_indices = list(range(len(self.previous_samples)))

        task_indices = task_indices[self.rank : self.total_size : self.num_replicas]
        if self.task_id > 0:
            prev_indices = prev_indices[self.rank : self.total_size : self.num_replicas]

        task_cycle = cycle(task_indices)
        prev_cycle = cycle(prev_indices) if self.task_id > 0 else None

        indices = []
        for _ in range(self.num_samples // 2):
            indices.append(self.task_samples[next(task_cycle)])
            if self.task_id > 0:
                indices.append(self.previous_samples[next(prev_cycle)])

        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch


# Example usage
if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from task_dataset_manager import get_task_dataset
    import torch.distributed as dist

    dataset= get_task_dataset(1)
    # sampler = ContinualSampler(dataset)
    # dataloader = DataLoader(dataset, batch_size=4096, sampler=sampler)

    dist.init_process_group(backend="gloo")

    distributed_sampler = DistributedContinualSampler(dataset)

    world_size = dist.get_world_size()
    rank = dist.get_rank()
    
    dataloader = DataLoader(dataset, batch_size=4096, sampler=distributed_sampler)

    print(f"Task {1}:")
    print(f"  Combined dataset size: {len(dataset)}")
    print(f"  Individual dataset sizes: {[len(d) for d in dataset.datasets]}")

    # Verify the balance in the first few batches
    current_task_samples = 0
    previous_task_samples = 0

    # print(f"Rank {rank} of {world_size}")
    for i, (data, target) in enumerate(dataloader):
        if i >= 5:  # Check first 5 batches
            break

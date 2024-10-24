import random
from torch.utils.data import ConcatDataset, DataLoader, Dataset
import torch
from sampler import (
    ContinualSampler,
)  # Assuming you placed the sampler in a separate file


# Example dataset class for testing
class DummyDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], idx  # Returning data and its index


# Test the ContinualSampler
def test_continual_sampler():
    # Create two dummy datasets
    dataset1 = DummyDataset([0, 1, 2, 3])
    dataset2 = DummyDataset([4, 5, 6, 7, 8])
    dataset3 = DummyDataset([9, 10, 11, 12, 13, 14])
    # Combine them into a ConcatDataset
    combined_dataset = ConcatDataset([dataset1, dataset2,dataset3])

    # Initialize the sampler
    sampler = ContinualSampler(combined_dataset)

    # Create a DataLoader with this sampler
    dataloader = DataLoader(combined_dataset, batch_size=6, sampler=sampler)

    # Verify the balance in the first few batches
    current_task_samples = 0
    previous_task_samples = 0

    print("Task and Previous Samples (indices):")
    for i, (data, target) in enumerate(dataloader):
        print(f"Batch {i}: {data.tolist()}")

        for d in data:
            if d in dataset3.data:
                current_task_samples += 1
            elif d in dataset2.data or d in dataset1.data:
                previous_task_samples += 1
        print(f"Current task samples count: {current_task_samples}")
        print(f"Previous task samples count: {previous_task_samples}")
        if i >= 5:  # Limit to first few batches
            break




if __name__ == "__main__":
    import sys
    sys.path.append("/home/paulj/projects/aml/mae")
    test_continual_sampler()

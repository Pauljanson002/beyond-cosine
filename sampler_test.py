from re import split
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets, transforms
import random
import os 

def reduce_dataset(dataset, reduction_factor):
    size = len(dataset)
    reduced_size = int(size * reduction_factor)
    indices = random.sample(range(size), reduced_size)
    return Subset(dataset, indices)


# Define transforms
transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
)

# List of datasets to use
dataset_classes = [
    datasets.MNIST,
    datasets.FashionMNIST,
]

# Load datasets
loaded_datasets = []
for i, dataset_class in enumerate(dataset_classes):
    try:
        dataset = dataset_class(
            root=f"{os.environ['HOME']}/data", train=True, download=True, transform=transform
        )
    except:
        dataset = dataset_class(
            root=f"{os.environ['HOME']}/data",
            split="mnist",
            download=True,
            transform=transform,
        )
    if i == 0:
        loaded_datasets.append(dataset)  # Keep first dataset full size
    else:
        reduced_dataset = reduce_dataset(dataset, 0.2)  # Reduce others to 20%
        loaded_datasets.append(reduced_dataset)

# Combine datasets
combined_dataset = ConcatDataset(loaded_datasets)

# Create a DataLoader
dataloader = DataLoader(combined_dataset, batch_size=64, shuffle=True)

# Process the combined dataset
processed_count = 0

for batch, (data, target) in enumerate(dataloader):
    processed_count += len(data)
    print(f"Processed batch {batch + 1}, total processed: {processed_count}")

print(f"\nTotal items processed: {processed_count}")

# Print statistics about each dataset
for i, dataset in enumerate(loaded_datasets):
    original_size = len(dataset_classes[i](root="./data", train=True, download=False))
    current_size = len(dataset)
    print(
        f"Dataset {i+1} - Original size: {original_size}, Current size: {current_size}"
    )

print(f"\nCombined dataset size: {len(combined_dataset)}")

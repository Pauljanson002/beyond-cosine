import torch
from torch.utils.data import ConcatDataset, Subset
from torchvision import datasets, transforms
import random
from util.task_datasets import imagenet_train, imagenet_val,cifar10_train,places2_train

def reduce_dataset(dataset, reduction_factor):
    size = len(dataset)
    reduced_size = int(size * reduction_factor)
    indices = random.sample(range(size), reduced_size)
    return Subset(dataset, indices)


def get_task_dataset(task_number):
    # Define transforms
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )

    # List of datasets
    dataset_classes = [
        imagenet_train,
        places2_train,
    ]

    if task_number < 0 or task_number >= len(dataset_classes):
        raise ValueError(
            f"Task number should be between 0 and {len(dataset_classes) - 1}"
        )

    loaded_datasets = []

    for i in range(task_number + 1):
        dataset = dataset_classes[i]()

        if i == task_number:
            loaded_datasets.append(dataset)  # Keep the main task dataset at full size
        else:
            reduced_dataset = reduce_dataset(
                dataset, 0.2
            )  # Reduce previous datasets to 20%
            loaded_datasets.append(reduced_dataset)

    if len(loaded_datasets) == 1:
        return loaded_datasets[0]
    else:
        ds= ConcatDataset(loaded_datasets)
        print(f"  Combined dataset size: {len(ds)}")
        sizes = [len(d) for d in ds.datasets]
        print(f"  Individual dataset sizes: {sizes}")
        return ds

# Example usage
if __name__ == "__main__":
    for task in range(2):
        dataset = get_task_dataset(task)
        print(f"Task {task}:")
        if isinstance(dataset, ConcatDataset):
            print(f"  Combined dataset size: {len(dataset)}")
            sizes = [len(d) for d in dataset.datasets]
            print(f"  Individual dataset sizes: {sizes}")
        else:
            print(f"  Dataset size: {len(dataset)}")
        print()

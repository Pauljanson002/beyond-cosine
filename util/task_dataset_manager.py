import torch
from torch.utils.data import ConcatDataset, Subset
from torchvision import datasets, transforms
import random
from util.task_datasets import (imagenet_train, imagenet_val, 
                                cifar10_train, 
                                places2_train, places2_val, 
                                firerisk_train, firerisk_val,
                                mri_train, mri_val)
                                
from typing import Dict, Tuple, Union

def reduce_dataset(dataset, reduction_factor):
    size = len(dataset)
    reduced_size = int(size * reduction_factor)
    indices = random.sample(range(size), reduced_size)
    return Subset(dataset, indices)


def get_task_dataset(task_number,reduction_factor=0.05):
    # Define transforms
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )

    # List of datasets
    dataset_classes = [
        imagenet_train,
        places2_train,
        firerisk_train,
        mri_train,
    ]

    if task_number < 0 or task_number >= len(dataset_classes):
        raise ValueError(
            f"Task number should be between 0 and {len(dataset_classes) - 1}"
        )

    loaded_datasets = []

    def get_dataset(i):
        return dataset_classes[i]()


    for i in range(task_number + 1):

        if i == task_number:
            loaded_datasets.append(get_dataset(i))  # Keep the main task dataset at full size
        else:
            if reduction_factor == 0: # No buffer
                pass
            elif reduction_factor == 1: # Full buffer
                loaded_datasets.append(get_dataset(i))
            else:
                reduced_dataset = reduce_dataset(
                    get_dataset(i), reduction_factor
                )  # Reduce previous datasets to 5%
                loaded_datasets.append(reduced_dataset)

    if len(loaded_datasets) == 1:
        return loaded_datasets[0]
    else:
        ds= ConcatDataset(loaded_datasets)
        print(f"  Combined dataset size: {len(ds)}")
        sizes = [len(d) for d in ds.datasets]
        try:
            names_of_datasets = [d.__class__.__name__ for d in ds.datasets]
            print(f"  Dataset names: {names_of_datasets}")
        except:
            print("Unable to get dataset names")
        print(f"  Individual dataset sizes: {sizes}")
        return ds
    
def get_finetune_dataset(task_number: int) -> Union[Tuple[datasets.ImageFolder, datasets.ImageFolder], Tuple[Subset, Subset]]:
    if task_number == 0:
        return imagenet_train(), imagenet_val()
    elif task_number == 1:
        return places2_train(), places2_val()
    elif task_number == 2:
        return firerisk_train(), firerisk_val()
    elif task_number == 3:
        return mri_train(), mri_val()
    else:
        raise ValueError(f"Task number {task_number} is not supported")

# Example usage
if __name__ == "__main__":
    for task in range(3):
        dataset = get_task_dataset(task)
        print(f"Task {task}:")
        if isinstance(dataset, ConcatDataset):
            print(f"  Combined dataset size: {len(dataset)}")
            sizes = [len(d) for d in dataset.datasets]
            print(f"  Individual dataset sizes: {sizes}")
        else:
            print(f"  Dataset size: {len(dataset)}")

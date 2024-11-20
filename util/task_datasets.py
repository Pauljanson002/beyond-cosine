import os
from torchvision import transforms, datasets
from torch.utils.data import Subset

transform_train = transforms.Compose(
    [
        transforms.RandomResizedCrop(
            224, scale=(0.2, 1.0), interpolation=3
        ),  # 3 is bicubic
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

transform_val = transforms.Compose([
            transforms.Resize(256, interpolation=3),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
def imagenet_train():
    dataset_train = datasets.ImageFolder(
        os.path.join(os.environ["DATA_PATH"], "imagenet/train"), transform=transform_train
    )
    return dataset_train

def imagenet_val():
    dataset_val = datasets.ImageFolder(
        os.path.join(os.environ["DATA_PATH"], "imagenet/val"),
        transform=transform_val,
    )
    return dataset_val

def cifar10_train():
    dataset_train = datasets.CIFAR10(
        root=os.path.join(os.environ["HOME"], "data"), train=True, download=True, transform=transform_train
    )
    return dataset_train


def places2_train():
    """
    Load the first 1 million images from the Places2 training dataset using ImageFolder.
    Returns:
        dataset_train: Subset of ImageFolder dataset for Places2
    """
    # Load the full dataset
    dataset_train = datasets.ImageFolder(
        os.path.join(os.environ["DATA_PATH"], "places/train_256_places365standard"),
        transform=transform_train
    )
    
    # Define the subset to include only the first 1 million images
    subset_size = 1_000_000
    indices = list(range(subset_size))
    
    # Create a subset dataset
    dataset_subset = Subset(dataset_train, indices)
    
    return dataset_subset


def places2_val():
    """
    Load Places2 validation dataset using ImageFolder
    Returns:
        dataset_val: ImageFolder dataset for Places2
    """
    dataset_val = datasets.ImageFolder(
        os.path.join(os.environ["DATA_PATH"], "places/val_256"),
        transform=transform_val
    )
    return dataset_val
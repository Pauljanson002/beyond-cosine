import os
from torchvision import transforms, datasets


transform_train = transforms.Compose(
    [
        transforms.RandomResizedCrop(
            224, scale=(0.2, 1.0), interpolation=3
        ),  # 3 is bicubic
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
def imagenet_train():
    dataset_train = datasets.ImageFolder(
        os.path.join(os.environ["DATA_PATH"], "imagenet/train"), transform=transform_train
    )
    return dataset_train

def imagenet_val():
    dataset_train = datasets.ImageFolder(
        os.path.join(os.environ["DATA_PATH"], "imagenet/val"),
        transform=transform_train,
    )
    return dataset_train

def cifar10_train():
    dataset_train = datasets.CIFAR10(
        root=os.path.join(os.environ["HOME"], "data"), train=True, download=True, transform=transform_train
    )
    return dataset_train


def places2_train():
    """
    Load Places2 training dataset using ImageFolder
    Returns:
        dataset_train: ImageFolder dataset for Places2
    """
    dataset_train = datasets.ImageFolder(
        os.path.join(os.environ["DATA_PATH"], "places/train_256_places365standard"),
        transform=transform_train
    )
    return dataset_train

def places2_val():
    """
    Load Places2 validation dataset using ImageFolder
    Returns:
        dataset_val: ImageFolder dataset for Places2
    """
    dataset_val = datasets.ImageFolder(
        os.path.join(os.environ["DATA_PATH"], "places/val_256"),
        transform=transform_train
    )
    return dataset_val
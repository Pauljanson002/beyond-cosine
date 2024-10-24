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
        os.path.join(os.environ["DATA_PATH"], "train"), transform=transform_train
    )
    return dataset_train

def imagenet_val():
    dataset_train = datasets.ImageFolder(
        os.path.join(os.environ["DATA_PATH"], "val"),
        transform=transform_train,
    )
    return dataset_train

def cifar10_train():
    dataset_train = datasets.CIFAR10(
        root=os.path.join(os.environ["HOME"], "data"), train=True, download=True, transform=transform_train
    )
    return dataset_train

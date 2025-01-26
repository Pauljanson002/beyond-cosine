import io
import os
from PIL import Image
import torch
from torch.utils.data import Dataset, Subset
from torchvision import transforms, datasets
from datasets import load_dataset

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



class FireRiskDataset(Dataset):
    """Custom Dataset for FireRisk that mimics ImageFolder structure"""
    def __init__(self, split="train", transform=None):
        self.dataset = load_dataset("danielz01/fire-risk", split=split)
        self.transform = transform
        
        # Create class_to_idx mapping similar to ImageFolder
        self.class_to_idx = {
            "Very Low": 0,
            "Non-burnable": 1,
            "Low": 2,
            "Moderate": 3,
            "High": 4,
            "Very High": 5,
            "Water": 6,
        }
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        sample = self.dataset[idx]
        
        # Convert image from bytes to PIL Image
        image = sample['image']
        if isinstance(image, bytes):
            image = Image.open(io.BytesIO(image))
        if image.mode != 'RGB':
            image = image.convert('RGB')
            
        label = sample['label']
        label = self.class_to_idx[label]
        if self.transform:
            image = self.transform(image)
            
        return image, label

def firerisk_train():
    """
    Load FireRisk training dataset
    Returns:
        dataset_train: FireRiskDataset for training
    """
    dataset_train = FireRiskDataset(
        split="train",
        transform=transform_train
    )
    return dataset_train

def firerisk_val():
    """
    Load FireRisk validation dataset
    Returns:
        dataset_val: FireRiskDataset for validation
    """
    dataset_val = FireRiskDataset(
        split="validation",
        transform=transform_val
    )
    return dataset_val
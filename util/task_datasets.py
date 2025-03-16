import io
import os
from PIL import Image
import torch
from torch.utils.data import Dataset, Subset
from torchvision import transforms, datasets
from datasets import load_dataset

import numpy as np
import pickle
import random

import time
import contextlib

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
    # subset_size = 1_000_000
    # indices = list(range(subset_size))
    
    # # Create a subset dataset
    # dataset_subset = Subset(dataset_train, indices)
    
    return dataset_train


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
        split="val",
        transform=transform_val
    )
    return dataset_val



@contextlib.contextmanager
def timer(name):
    start = time.time()
    yield
    end = time.time()
    print(f"{name} took {end - start:.2f} seconds")

class MRIDataset(Dataset):
    """Custom Dataset for FireRisk that mimics ImageFolder structure"""

    def __init__(self, split="train", transform=None):
        self.data_root = "/lustre/orion/bif151/world-shared/mri_data_isaac_nafi"
        self.split = split
        self.transform = transform

        # Create a dictionary to store image paths and their corresponding labels
        with timer("Building data dictionary"):
            self.data_dict = {}
            for dir_name in os.listdir(self.data_root):
                dir_path = os.path.join(self.data_root, dir_name)
                if os.path.isdir(dir_path):
                    # Get all files in directory
                    files = os.listdir(dir_path)
                    # Find matching image/label pairs
                    image_label_pairs = []
                    for f in files:
                        if '_image' in f and f.endswith('.npy'):
                            base = f.split('_image')[0]
                            label_file = base + '_label' + f.split('_image')[1]
                            if label_file in files:
                                image_label_pairs.append((
                                    os.path.join(dir_path, f),
                                    os.path.join(dir_path, label_file)
                                ))
                    
                    self.data_dict[dir_name] = {
                        'path': dir_path,
                        'pairs': image_label_pairs
                    }

        with timer("Loading/caching labels"):    
            # Create cache directory if it doesn't exist
            cache_dir = os.path.join(self.data_root, '.cache')
            os.makedirs(cache_dir, exist_ok=True)
            cache_file = os.path.join(cache_dir, f'{split}_labels.pkl')

            # Try to load from cache first
            if os.path.exists(cache_file):
                with open(cache_file, 'rb') as f:
                    self.image_labels = pickle.load(f)
            else:
                # Load and process labels if cache doesn't exist
                self.image_labels = {}
                for dir_name, dir_data in self.data_dict.items():
                    for img_path, label_path in dir_data['pairs']:
                        # Load label file
                        label_array = np.load(label_path)
                        # Get unique classes in this image
                        unique_labels = np.unique(label_array)
                        # Store mapping from image path to its unique labels
                        self.image_labels[img_path] = unique_labels

                # Cache the results
                with open(cache_file, 'wb') as f:
                    pickle.dump(self.image_labels, f)

        with timer("Building label mappings"):
            # Create mapping of multi-label combinations to examples for each directory
            for dir_name, dir_data in self.data_dict.items():
                label_to_examples = {}
                for img_path, _ in dir_data['pairs']:
                    # Get unique labels for this image and convert to sorted tuple
                    labels = tuple(sorted(self.image_labels[img_path]))
                    if labels not in label_to_examples:
                        label_to_examples[labels] = []
                    label_to_examples[labels].append(img_path)
                
                # Add the mapping to data_dict
                self.data_dict[dir_name]['label_to_examples'] = label_to_examples

        with timer("Computing statistics"):
            # Count occurrences of each class and label combination across dataset
            class_counts = {0: 0, 1: 0, 2: 0, 3: 0}
            combination_counts = {}
            
            for img_path, labels in self.image_labels.items():
                # Count individual classes
                for label in labels:
                    class_counts[label] += 1
                
                # Count label combinations
                label_combo = tuple(sorted(labels))
                combination_counts[label_combo] = combination_counts.get(label_combo, 0) + 1

            print("\nClass distribution across dataset:")
            print(f"Empty (0): {class_counts[0]} instances")
            print(f"Non-tumor (1): {class_counts[1]} instances") 
            print(f"Benign Tumor (2): {class_counts[2]} instances")
            print(f"Malignant Tumor (3): {class_counts[3]} instances")
            print(f"Total instances: {sum(class_counts.values())}")
            
            print("\nLabel combination distribution:")
            for combo, count in sorted(combination_counts.items()):
                print(f"Labels {combo}: {count} instances")
            print()

        self.class_to_idx = {
            "Empty": 0,
            "Non-tumor": 1,
            "Benign Tumor": 2,
            "Malignant Tumor": 3,
        }
        self.val_pct = 0.15

        with timer("Creating train/val splits"):
            # Create train/val splits for each directory
            random.seed(42)  # For reproducibility
            self.train_examples = []
            self.val_examples = []

            # Create mapping of label combinations to all examples across directories
            label_combo_to_examples = {}
            for dir_data in self.data_dict.values():
                for label_combo, examples in dir_data['label_to_examples'].items():
                    if label_combo not in label_combo_to_examples:
                        label_combo_to_examples[label_combo] = []
                    label_combo_to_examples[label_combo].extend(examples)

            # Process each label combination
            for label_combo, examples in label_combo_to_examples.items():
                # Sort and shuffle examples
                examples = sorted(examples)
                random.shuffle(examples)

                # Calculate validation size
                val_size = -(-int(len(examples) * self.val_pct) // 1)  # Ceiling division

                # Split into train and validation
                val_examples = examples[:val_size]
                train_examples = examples[val_size:]

                self.val_examples.extend(val_examples)
                self.train_examples.extend(train_examples)

            # Set the appropriate examples based on split
            if self.split == "train":
                self.dataset = [{'image': img_path, 'label': self.image_labels[img_path]} 
                              for img_path in self.train_examples]
            else:  # val split
                self.dataset = [{'image': img_path, 'label': self.image_labels[img_path]} 
                              for img_path in self.val_examples]

        # Print statistics for train/val splits
        print("\nDataset split statistics:")
        print(f"Training examples: {len(self.train_examples)}")
        print(f"Validation examples: {len(self.val_examples)}")
        
        # Calculate label combination distribution for each split
        train_combo_counts = {}
        val_combo_counts = {}
        
        for img_path in self.train_examples:
            labels = tuple(sorted(self.image_labels[img_path]))
            train_combo_counts[labels] = train_combo_counts.get(labels, 0) + 1
                
        for img_path in self.val_examples:
            labels = tuple(sorted(self.image_labels[img_path]))
            val_combo_counts[labels] = val_combo_counts.get(labels, 0) + 1
        
        print("\nTraining set label combination distribution:")
        for combo, count in sorted(train_combo_counts.items()):
            print(f"Labels {combo}: {count} instances")
        
        print("\nValidation set label combination distribution:")
        for combo, count in sorted(val_combo_counts.items()):
            print(f"Labels {combo}: {count} instances")


        
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        sample = self.dataset[idx]
        
        # Convert image from bytes to PIL Image
        image = np.load(sample['image'])[:,:,:3]
        # Convert numpy array to PIL Image for transforms
        image = Image.fromarray(image.astype('float32'), mode='RGB')
            
        label = sample['label']
        if self.transform:
            image = self.transform(image)
        # Convert label to one-hot encoding
        num_classes = 4  # Four classes
        label_onehot = torch.zeros(num_classes)
        label_onehot[label.astype(int)] = 1.0
        label = label_onehot
        # print('image shape: ', image.shape)
        # print('label shape: ', label.shape)
            
        return image, label

def mri_train():
    """
    Load FireRisk training dataset
    Returns:
        dataset_train: FireRiskDataset for training
    """
    dataset_train = MRIDataset(
        split="train",
        transform=transform_train
    )
    return dataset_train

def mri_val():
    """
    Load FireRisk validation dataset
    Returns:
        dataset_val: FireRiskDataset for validation
    """
    dataset_val = MRIDataset(
        split="val",
        transform=transform_val
    )
    return dataset_val


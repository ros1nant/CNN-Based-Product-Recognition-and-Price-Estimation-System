import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms
from PIL import Image

def get_price_mapping(csv_path):
    df = pd.read_csv(csv_path)
    return dict(zip(df.category, df.price))

def get_data_transforms(input_size=224):
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(input_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return train_transforms, val_transforms

def load_datasets(data_dir, train_transforms, val_transforms):
    # Load full dataset with no transforms (we'll assign later)
    full_dataset = datasets.ImageFolder(data_dir)
    # Get class names
    class_names = full_dataset.classes
    
    # Split indices
    total = len(full_dataset)
    train_size = int(0.7 * total)
    val_size = int(0.15 * total)
    test_size = total - train_size - val_size
    train_indices, val_indices, test_indices = random_split(
        range(total), [train_size, val_size, test_size]
    )
    
    # Create subset datasets with appropriate transforms
    train_dataset = SubsetWithTransform(full_dataset, train_indices, transform=train_transforms)
    val_dataset = SubsetWithTransform(full_dataset, val_indices, transform=val_transforms)
    test_dataset = SubsetWithTransform(full_dataset, test_indices, transform=val_transforms)
    
    return train_dataset, val_dataset, test_dataset, class_names

class SubsetWithTransform(torch.utils.data.Dataset):
    """Wrapper to apply transforms to a subset of a dataset."""
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __getitem__(self, idx):
        x, y = self.dataset[self.indices[idx]]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.indices)
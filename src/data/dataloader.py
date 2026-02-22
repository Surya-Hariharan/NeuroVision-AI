"""
Data loading for brain tumor classification

Handles loading preprocessed data from numpy arrays or
building dataset from image files.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, Callable
from pathlib import Path


class BrainTumorDataset(Dataset):
    """
    Brain Tumor Classification Dataset
    
    Loads preprocessed data from numpy arrays or raw images.
    
    Args:
        data_path: Path to X data (numpy array or directory)
        labels_path: Path to y labels (numpy array)
        transform: Optional transform function
        is_train: Whether this is training data (for augmentation)
    """
    
    def __init__(
        self,
        data_path: str,
        labels_path: str,
        transform: Optional[Callable] = None,
        is_train: bool = True
    ):
        self.data_path = Path(data_path)
        self.labels_path = Path(labels_path)
        self.transform = transform
        self.is_train = is_train
        
        # Load data
        self.X = np.load(data_path)
        self.y = np.load(labels_path)
        
        # Convert to float32 if needed
        if self.X.dtype != np.float32:
            self.X = self.X.astype(np.float32)
        if self.y.dtype != np.float32:
            self.y = self.y.astype(np.float32)
        
        print(f"Loaded dataset: {len(self)} samples")
        print(f"  X shape: {self.X.shape}, dtype: {self.X.dtype}")
        print(f"  y shape: {self.y.shape}, dtype: {self.y.dtype}")
        print(f"  Class distribution: {np.bincount(self.y.astype(int))}")
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample
        
        Returns:
            image: Tensor (C, H, W)
            label: Tensor (1,)
        """
        # Get image and label
        image = self.X[idx]  # (H, W, C) or (C, H, W)
        label = self.y[idx]
        
        # Ensure NCHW format
        if image.ndim == 3 and image.shape[-1] == 3:
            image = np.transpose(image, (2, 0, 1))  # HWC -> CHW
        
        # Apply transforms
        if self.transform is not None:
            # Albumentations expects HWC
            image_hwc = np.transpose(image, (1, 2, 0))
            augmented = self.transform(image=image_hwc)
            image = augmented['image']  # Returns tensor in CHW
        else:
            image = torch.from_numpy(image)
        
        label = torch.tensor([label], dtype=torch.float32)
        
        return image, label


def create_dataloaders(
    train_data_path: str,
    train_labels_path: str,
    val_data_path: str,
    val_labels_path: str,
    batch_size: int = 16,
    num_workers: int = 0,
    train_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders
    
    Args:
        train_data_path: Path to training data numpy file
        train_labels_path: Path to training labels numpy file
        val_data_path: Path to validation data numpy file
        val_labels_path: Path to validation labels numpy file
        batch_size: Batch size
        num_workers: Number of dataloader workers
        train_transform: Training augmentation pipeline
        val_transform: Validation preprocessing pipeline
        pin_memory: Whether to pin memory for faster GPU transfer
        
    Returns:
        train_loader: Training dataloader
        val_loader: Validation dataloader
    """
    # Create datasets
    train_dataset = BrainTumorDataset(
        train_data_path,
        train_labels_path,
        transform=train_transform,
        is_train=True
    )
    
    val_dataset = BrainTumorDataset(
        val_data_path,
        val_labels_path,
        transform=val_transform,
        is_train=False
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True  # Drop incomplete batches for batch norm stability
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    print(f"\nDataLoaders created:")
    print(f"  Train: {len(train_loader)} batches ({len(train_dataset)} samples)")
    print(f"  Val:   {len(val_loader)} batches ({len(val_dataset)} samples)")
    
    return train_loader, val_loader

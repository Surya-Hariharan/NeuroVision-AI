"""
Dataset and DataLoader utilities for brain tumor classification

Handles loading preprocessed 2D slice data with 3-channel pseudo-3D input.
Supports patient-level split data with TAR-based labeling.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, Callable
from pathlib import Path


class BrainTumorDataset(Dataset):
    """
    Brain Tumor 2D Slice Dataset
    
    Loads preprocessed 3-channel slice data (3-slice stacking) from numpy arrays.
    Each sample represents a 2D axial slice with contextual slices stacked as channels.
    
    Expected data format:
        - X: (N, H, W, 3) or (N, 3, H, W) - 3-channel pseudo-3D slices
        - y: (N,) - binary labels (0: TAR < 1%, 1: TAR >= 1%)
    
    Args:
        data_path: Path to X data numpy array (.npy file)
        labels_path: Path to y labels numpy array (.npy file)
        transform: Optional Albumentations transform pipeline
        is_train: Whether this is training data (for logging purposes)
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
        
        # Validate paths
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")
        if not self.labels_path.exists():
            raise FileNotFoundError(f"Labels file not found: {labels_path}")
        
        # Load data
        self.X = np.load(str(data_path))
        self.y = np.load(str(labels_path))
        
        # Convert to float32 if needed
        if self.X.dtype != np.float32:
            self.X = self.X.astype(np.float32)
        if self.y.dtype != np.float32:
            self.y = self.y.astype(np.float32)
        
        # Validate shapes
        assert self.X.ndim == 4, f"Expected 4D data (N, H, W, C) or (N, C, H, W), got {self.X.shape}"
        assert self.y.ndim == 1, f"Expected 1D labels (N,), got {self.y.shape}"
        assert len(self.X) == len(self.y), f"Data/label mismatch: {len(self.X)} vs {len(self.y)}"
        
        # Log dataset info
        split_name = "Train" if is_train else "Val/Test"
        print(f"\n{split_name} Dataset loaded:")
        print(f"  Samples: {len(self)}")
        print(f"  X shape: {self.X.shape}, dtype: {self.X.dtype}")
        print(f"  y shape: {self.y.shape}, dtype: {self.y.dtype}")
        
        # Debug: Log data range for first 10 non-zero samples to verify normalization
        print(f"\n  Data Range Verification (first 10 non-zero samples):")
        count = 0
        for i, sample in enumerate(self.X[:50]):  # Check first 50 samples
            if sample.max() > 0:  # Skip all-zero slices
                print(f"    Sample {i:3d}: min={sample.min():7.3f}, max={sample.max():7.3f}, mean={sample.mean():7.3f}, std={sample.std():7.3f}")
                count += 1
                if count >= 10:
                    break
        
        if count == 0:
            print("    Warning: No non-zero samples found in first 50 samples")
        
        # Class distribution
        unique, counts = np.unique(self.y.astype(int), return_counts=True)
        print(f"\n  Class distribution:")
        for cls, cnt in zip(unique, counts):
            print(f"    Class {cls}: {cnt} ({cnt/len(self)*100:.1f}%)")
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample
        
        Args:
            idx: Sample index
            
        Returns:
            image: Tensor (3, H, W) - 3-channel slice
            label: Tensor (1,) - binary label
        """
        # Get image and label
        image = self.X[idx]  # (H, W, 3) or (3, H, W)
        label = self.y[idx]
        
        # Ensure channels-first format (C, H, W)
        if image.ndim == 3 and image.shape[-1] == 3:
            image = np.transpose(image, (2, 0, 1))  # HWC -> CHW
        
        # Apply transforms if provided
        if self.transform is not None:
            # Albumentations expects HWC format
            image_hwc = np.transpose(image, (1, 2, 0))  # CHW -> HWC
            augmented = self.transform(image=image_hwc)
            image = augmented['image']  # Returns tensor in CHW format
        else:
            # Convert to tensor without augmentation
            image = torch.from_numpy(image)
        
        # Label as tensor
        label = torch.tensor([label], dtype=torch.float32)
        
        return image, label
    
    def get_class_weights(self) -> torch.Tensor:
        """
        Compute class weights for handling class imbalance
        
        Returns:
            Tensor of weights for each class [class_0_weight, class_1_weight]
        """
        unique, counts = np.unique(self.y.astype(int), return_counts=True)
        total = len(self.y)
        
        # Inverse frequency weighting
        weights = total / (len(unique) * counts)
        
        return torch.tensor(weights, dtype=torch.float32)


def create_dataloaders(
    train_data_path: str,
    train_labels_path: str,
    val_data_path: str,
    val_labels_path: str,
    batch_size: int = 16,
    num_workers: int = 0,
    train_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None,
    pin_memory: bool = True,
    drop_last_train: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders
    
    Args:
        train_data_path: Path to training data .npy file
        train_labels_path: Path to training labels .npy file
        val_data_path: Path to validation data .npy file
        val_labels_path: Path to validation labels .npy file
        batch_size: Batch size for both loaders
        num_workers: Number of dataloader worker processes (0 for Windows)
        train_transform: Training augmentation pipeline
        val_transform: Validation preprocessing pipeline
        pin_memory: Pin memory for faster GPU transfer
        drop_last_train: Drop last incomplete batch in training
        
    Returns:
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
    """
    # Create datasets
    train_dataset = BrainTumorDataset(
        data_path=train_data_path,
        labels_path=train_labels_path,
        transform=train_transform,
        is_train=True
    )
    
    val_dataset = BrainTumorDataset(
        data_path=val_data_path,
        labels_path=val_labels_path,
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
        drop_last=drop_last_train  # Drop incomplete batches for stable batch norm
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    # Summary
    print(f"\nDataLoaders created:")
    print(f"  Train: {len(train_loader)} batches × {batch_size} = {len(train_dataset)} samples")
    print(f"  Val:   {len(val_loader)} batches × {batch_size} ≈ {len(val_dataset)} samples")
    print(f"  Workers: {num_workers}, Pin memory: {pin_memory}")
    
    return train_loader, val_loader


def create_test_dataloader(
    test_data_path: str,
    test_labels_path: str,
    batch_size: int = 16,
    num_workers: int = 0,
    test_transform: Optional[Callable] = None,
    pin_memory: bool = True
) -> DataLoader:
    """
    Create test dataloader
    
    Args:
        test_data_path: Path to test data .npy file
        test_labels_path: Path to test labels .npy file
        batch_size: Batch size
        num_workers: Number of dataloader workers
        test_transform: Test preprocessing pipeline
        pin_memory: Pin memory for faster GPU transfer
        
    Returns:
        test_loader: Test DataLoader
    """
    test_dataset = BrainTumorDataset(
        data_path=test_data_path,
        labels_path=test_labels_path,
        transform=test_transform,
        is_train=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    print(f"\nTest DataLoader created:")
    print(f"  Test: {len(test_loader)} batches × {batch_size} ≈ {len(test_dataset)} samples")
    
    return test_loader

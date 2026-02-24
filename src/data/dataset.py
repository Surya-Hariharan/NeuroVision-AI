"""  
Dataset and DataLoader utilities for brain tumor classification

Handles loading preprocessed 2D slice data with 3-channel pseudo-3D input.
Supports patient-level split data with TAR-based labeling.
"""

import os
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, Callable, Union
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
        data_path: Path to X data numpy array (.npy file) or numpy array directly
        labels_path: Path to y labels numpy array (.npy file) or numpy array directly
        transform: Optional Albumentations transform pipeline
        is_train: Whether this is training data (for logging purposes)
    """
    
    def __init__(
        self,
        data_path: Union[str, np.ndarray],
        labels_path: Union[str, np.ndarray],
        transform: Optional[Callable] = None,
        is_train: bool = True
    ):
        self.transform = transform
        self.is_train = is_train
        
        # Handle both file paths and numpy arrays
        if isinstance(data_path, np.ndarray):
            # Direct numpy array input
            self.X = data_path
            self.data_path = None
        else:
            # File path input
            self.data_path = Path(data_path)
            if not self.data_path.exists():
                raise FileNotFoundError(f"Data file not found: {data_path}")
            self.X = np.load(str(data_path))
        
        if isinstance(labels_path, np.ndarray):
            # Direct numpy array input
            self.y = labels_path
            self.labels_path = None
        else:
            # File path input
            self.labels_path = Path(labels_path)
            if not self.labels_path.exists():
                raise FileNotFoundError(f"Labels file not found: {labels_path}")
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
        print(f"\n{split_name} Dataset: {len(self)} samples | X shape: {self.X.shape} | y shape: {self.y.shape}")
        
        # Data range check (first non-zero sample only)
        for sample in self.X[:20]:
            if sample.max() > 0:
                print(f"  Data range: [{sample.min():.2f}, {sample.max():.2f}] | mean={sample.mean():.2f}, std={sample.std():.2f}")
                break
        
        # Class distribution
        unique, counts = np.unique(self.y.astype(int), return_counts=True)
        print(f"  Classes: " + " | ".join([f"Class {cls}: {cnt} ({cnt/len(self)*100:.1f}%)" for cls, cnt in zip(unique, counts)]))
    
    @property
    def data(self) -> np.ndarray:
        """Alias for X data (for backward compatibility)"""
        return self.X
    
    @property
    def labels(self) -> np.ndarray:
        """Alias for y labels (for backward compatibility)"""
        return self.y
    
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
    print(f"\nDataLoaders: Train={len(train_dataset)} samples ({len(train_loader)} batches) | Val={len(val_dataset)} samples ({len(val_loader)} batches) | Workers={num_workers}")
    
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
    
    print(f"\nTest DataLoader: {len(test_dataset)} samples ({len(test_loader)} batches)")
    
    return test_loader


class BrainTumorDatasetWithPatientID(BrainTumorDataset):
    """
    Extended Brain Tumor Dataset that returns patient IDs
    
    Used for patient-level evaluation metrics.
    Extracts patient IDs from metadata.csv or infers from filenames.
    
    Args:
        data_path: Path to X data numpy array (.npy file)
        labels_path: Path to y labels numpy array (.npy file)
        metadata_path: Path to metadata.csv file (optional)
        transform: Optional Albumentations transform pipeline
        is_train: Whether this is training data
    """
    
    def __init__(
        self,
        data_path: str,
        labels_path: str,
        metadata_path: Optional[str] = None,
        transform: Optional[Callable] = None,
        is_train: bool = True
    ):
        super().__init__(data_path, labels_path, transform, is_train)
        
        # Load patient IDs from metadata
        self.patient_ids = self._load_patient_ids(metadata_path)
        
        print(f"  Unique patients: {len(set(self.patient_ids))}")
    
    def _load_patient_ids(self, metadata_path: Optional[str]) -> list:
        """
        Load patient IDs from metadata file or infer from data directory
        
        Args:
            metadata_path: Path to metadata.csv
            
        Returns:
            List of patient IDs (one per slice)
        """
        if metadata_path is not None and Path(metadata_path).exists():
            # Load from metadata.csv
            metadata = pd.read_csv(metadata_path)
            
            # Determine split from data path
            split = self._determine_split()
            
            # Filter metadata for this split
            split_meta = metadata[metadata['split'] == split].reset_index(drop=True)
            
            if len(split_meta) != len(self.X):
                print(f"  WARNING: Metadata length ({len(split_meta)}) != data length ({len(self.X)})")
                print(f"  Falling back to filename-based patient ID extraction")
                return self._extract_patient_ids_from_filenames(split_meta)
            
            patient_ids = split_meta['patient_id'].tolist()
            return patient_ids
        else:
            # Infer from directory structure
            print(f"  Metadata not found, inferring patient IDs from data structure...")
            return self._infer_patient_ids_from_indices()
    
    def _determine_split(self) -> str:
        """
        Determine split (train/val/test) from data path
        """
        data_path_str = str(self.data_path).lower()
        
        if 'train' in data_path_str:
            return 'train'
        elif 'val' in data_path_str:
            return 'val'
        elif 'test' in data_path_str:
            return 'test'
        else:
            # Default to val for backward compatibility
            return 'val'
    
    def _extract_patient_ids_from_filenames(self, metadata: pd.DataFrame) -> list:
        """
        Extract patient IDs from filenames in metadata
        """
        patient_ids = []
        
        for filename in metadata['filename']:
            # Extract patient ID from filename (e.g., BraTS2021_00002_slice_001.npy -> BraTS2021_00002)
            match = re.match(r'(BraTS\d+_\d+)', filename)
            if match:
                patient_ids.append(match.group(1))
            else:
                patient_ids.append('unknown')
        
        return patient_ids
    
    def _infer_patient_ids_from_indices(self) -> list:
        """
        Infer patient IDs by grouping consecutive slices
        
        Assumes slices are ordered by patient (typical for BraTS)
        Groups ~140-155 slices per patient
        """
        patient_ids = []
        slices_per_patient = 140  # Approximate for BraTS
        
        for idx in range(len(self.X)):
            patient_num = idx // slices_per_patient
            patient_ids.append(f"patient_{patient_num:04d}")
        
        return patient_ids
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """
        Get a single sample with patient ID
        
        Args:
            idx: Sample index
            
        Returns:
            image: Tensor (3, H, W) - 3-channel slice
            label: Tensor (1,) - binary label
            patient_id: Patient identifier string
        """
        image, label = super().__getitem__(idx)
        patient_id = self.patient_ids[idx]
        
        return image, label, patient_id


def create_eval_dataloader_with_patient_ids(
    data_path: str,
    labels_path: str,
    metadata_path: Optional[str] = None,
    batch_size: int = 16,
    num_workers: int = 0,
    transform: Optional[Callable] = None,
    pin_memory: bool = True
) -> DataLoader:
    """
    Create evaluation dataloader that returns patient IDs
    
    Args:
        data_path: Path to data .npy file
        labels_path: Path to labels .npy file
        metadata_path: Path to metadata.csv (optional)
        batch_size: Batch size
        num_workers: Number of dataloader workers
        transform: Preprocessing pipeline
        pin_memory: Pin memory for faster GPU transfer
        
    Returns:
        DataLoader with (image, label, patient_id) tuples
    """
    dataset = BrainTumorDatasetWithPatientID(
        data_path=data_path,
        labels_path=labels_path,
        metadata_path=metadata_path,
        transform=transform,
        is_train=False
    )
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    print(f"\nEvaluation DataLoader: {len(dataset)} samples ({len(loader)} batches) | {len(set(dataset.patient_ids))} patients")
    
    return loader

"""
Image transforms and augmentation pipelines for brain MRI

Uses Albumentations library for efficient augmentation tailored to medical images.
All transforms use ImageNet normalization for pretrained ResNet compatibility.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(img_size: int = 224):
    """
    Training augmentation pipeline for brain MRI slices
    
    Includes medical imaging-appropriate augmentations:
        - Geometric: rotation, shift, scale, elastic deformation
        - Intensity: brightness, contrast, noise
        - Spatial: grid distortion
        
    All augmentations preserve anatomical feasibility while
    providing diversity for robust model training.
    
    Args:
        img_size: Target image size (height and width)
        
    Returns:
        Albumentations composition pipeline
    """
    return A.Compose([
        # Resize to target resolution
        A.Resize(img_size, img_size),
        
        # Elastic deformation (common artifact in medical images)
        A.OneOf([
            A.ElasticTransform(
                alpha=1.0,
                sigma=20,
                alpha_affine=10,
                p=0.5
            ),
            A.GridDistortion(p=0.5)
        ], p=0.5),
        
        # Geometric augmentations (preserve brain anatomy)
        A.ShiftScaleRotate(
            shift_limit=0.05,  # Small shifts to keep brain centered
            scale_limit=0.1,   # Minor scale changes
            rotate_limit=15,   # Limited rotation (brain orientation)
            border_mode=0,
            p=0.7
        ),
        
        # Random flips (brain symmetry)
        A.OneOf([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
        ], p=0.3),
        
        # Intensity augmentations (simulate scanner variations)
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        
        # Noise and blur (simulate acquisition artifacts)
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
            A.GaussianBlur(blur_limit=(3, 5), p=0.5),
        ], p=0.3),
        
        # NOTE: Data is pre-normalized during slice extraction (ImageNet mean/std).
        # .npy files contain float32 tensors in range ~[-3, +3].
        # Do NOT apply A.Normalize() again - it would cause double normalization.
        
        # Convert to PyTorch tensor (C, H, W)
        ToTensorV2(),
    ])


def get_val_transforms(img_size: int = 224):
    """
    Validation preprocessing pipeline
    
    Deterministic preprocessing only (no augmentation):
        - Resize to target resolution
        - Normalize with ImageNet statistics
        - Convert to tensor
        
    Args:
        img_size: Target image size (height and width)
        
    Returns:
        Albumentations composition pipeline
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        
        # NOTE: Data is pre-normalized during slice extraction (ImageNet mean/std).
        # .npy files contain float32 tensors in range ~[-3, +3].
        # Do NOT apply A.Normalize() again - it would cause double normalization.
        
        # Convert to PyTorch tensor
        ToTensorV2(),
    ])


def get_test_transforms(img_size: int = 224):
    """
    Test preprocessing pipeline
    
    Identical to validation transforms for consistency.
    
    Args:
        img_size: Target image size (height and width)
        
    Returns:
        Albumentations composition pipeline
    """
    return get_val_transforms(img_size)


def get_test_time_augmentation(img_size: int = 224):
    """
    Test-time augmentation (TTA) pipeline
    
    Generates multiple augmented versions of test images for ensemble prediction.
    Predictions are averaged across augmentations for improved robustness.
    
    Variants:
        1. Original
        2. Horizontal flip
        3. Vertical flip
        4. Rotate +15°
        5. Rotate -15°
    
    Args:
        img_size: Target image size (height and width)
        
    Returns:
        List of augmentation composition pipelines
    """
    # Base preprocessing (normalization + tensor conversion)
    base_transforms = [
        A.Resize(img_size, img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2(),
    ]
    
    # TTA variants
    tta_transforms = [
        # Original (no augmentation)
        A.Compose(base_transforms),
        
        # Horizontal flip
        A.Compose([A.HorizontalFlip(p=1.0)] + base_transforms),
        
        # Vertical flip
        A.Compose([A.VerticalFlip(p=1.0)] + base_transforms),
        
        # Rotate +15 degrees
        A.Compose([A.Rotate(limit=(15, 15), p=1.0)] + base_transforms),
        
        # Rotate -15 degrees
        A.Compose([A.Rotate(limit=(-15, -15), p=1.0)] + base_transforms),
    ]
    
    return tta_transforms


def get_inference_transforms(img_size: int = 224):
    """
    Inference preprocessing pipeline
    
    Minimal preprocessing for production inference.
    Identical to test transforms.
    
    Args:
        img_size: Target image size (height and width)
        
    Returns:
        Albumentations composition pipeline
    """
    return get_test_transforms(img_size)

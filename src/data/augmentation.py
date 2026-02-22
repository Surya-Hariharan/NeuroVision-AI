"""
Data augmentation for medical images

Uses Albumentations library for efficient augmentation pipeline
tailored for brain MRI images.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(img_size: int = 224):
    """
    Get training augmentation pipeline
    
    Includes medical imaging-appropriate augmentations:
        - Geometric: rotation, shift, scale, elastic deformation
        - Intensity: brightness, contrast, noise
        - Spatial: grid distortion
        
    Args:
        img_size: Target image size
        
    Returns:
        Albumentations composition
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        
        # Elastic deformation (common in medical images)
        A.OneOf([
            A.ElasticTransform(
                alpha=1.0,
                sigma=20,
                alpha_affine=10,
                p=0.5
            ),
            A.GridDistortion(p=0.5)
        ], p=0.5),
        
        # Geometric augmentations
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.1,
            rotate_limit=15,
            border_mode=0,
            p=0.7
        ),
        
        A.OneOf([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
        ], p=0.3),
        
        # Intensity augmentations
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        
        # Noise augmentation
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
            A.GaussianBlur(blur_limit=(3, 5), p=0.5),
        ], p=0.3),
        
        # Normalization (ImageNet stats for pretrained models)
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        
        ToTensorV2(),
    ])


def get_val_transforms(img_size: int = 224):
    """
    Get validation preprocessing pipeline
    
    Only includes deterministic preprocessing:
        - Resize
        - Normalization
        - Tensor conversion
        
    Args:
        img_size: Target image size
        
    Returns:
        Albumentations composition
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        
        # Normalization (ImageNet stats)
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        
        ToTensorV2(),
    ])


def get_test_time_augmentation():
    """
    Get test-time augmentation (TTA) pipeline
    
    Generates multiple augmented versions of test images
    for ensemble prediction.
    
    Returns:
        List of augmentation compositions
    """
    base_transforms = [
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2(),
    ]
    
    tta_transforms = [
        # Original
        A.Compose(base_transforms),
        
        # Horizontal flip
        A.Compose([A.HorizontalFlip(p=1.0)] + base_transforms),
        
        # Vertical flip
        A.Compose([A.VerticalFlip(p=1.0)] + base_transforms),
        
        # Rotate +15
        A.Compose([A.Rotate(limit=(15, 15), p=1.0)] + base_transforms),
        
        # Rotate -15
        A.Compose([A.Rotate(limit=(-15, -15), p=1.0)] + base_transforms),
    ]
    
    return tta_transforms

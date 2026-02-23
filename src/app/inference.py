"""
Inference module for brain tumor classification

Handles model loading and prediction for deployment.
Independent of training code and datasets.
"""

import os
import sys
from pathlib import Path
from typing import Union, Tuple, Optional
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.factory import create_model, load_checkpoint


class BrainTumorInference:
    """
    Production inference class for brain tumor classification
    
    This class provides a clean interface for loading models and making predictions
    without any dependencies on training code or datasets.
    """
    
    def __init__(
        self,
        model_path: str,
        model_name: str = "BaselineResNet34",
        device: Optional[str] = None,
        img_size: int = 224
    ):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to trained model checkpoint (.pt or .pth file)
            model_name: Name of model architecture ('BaselineResNet34' or 'TumorNet34Bayes')
            device: Device to run inference on ('cuda' or 'cpu'). Auto-detected if None.
            img_size: Input image size (default: 224)
        """
        self.model_path = Path(model_path)
        self.model_name = model_name
        self.img_size = img_size
        
        # Setup device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
        
        # Setup preprocessing
        self.transform = self._get_inference_transforms()
        
        print(f"✓ Model loaded from: {self.model_path}")
        print(f"✓ Device: {self.device}")
        print(f"✓ Model: {self.model_name}")
    
    def _load_model(self) -> nn.Module:
        """Load model from checkpoint"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        # Create model architecture
        model = create_model(
            model_name=self.model_name,
            num_classes=1,
            dropout_p=0.5,
            pretrained=False,  # We're loading trained weights
            freeze_backbone=False,
            in_channels=3
        )
        
        # Load weights
        try:
            load_checkpoint(model, str(self.model_path), self.device, strict=True)
        except Exception as e:
            print(f"Warning: Failed to load with strict=True, trying strict=False")
            load_checkpoint(model, str(self.model_path), self.device, strict=False)
        
        model = model.to(self.device)
        return model
    
    def _get_inference_transforms(self) -> A.Compose:
        """
        Get preprocessing transforms for inference
        
        Uses same preprocessing as validation (no augmentation).
        
        NOTE: Training data (.npy files) is pre-normalized using per-volume z-score.
        For inference on new images, they should be z-score normalized to match
        training data distribution (mean≈0, std≈1, range≈[-5, +5]).
        """
        return A.Compose([
            A.Resize(self.img_size, self.img_size),
            # NOTE: No normalization here - data should already be z-score normalized
            # If working with raw images, apply z-score normalization before calling this
            ToTensorV2(),
        ])
    
    def preprocess_image(self, image: Union[str, Path, np.ndarray, Image.Image]) -> torch.Tensor:
        """
        Preprocess image for inference
        
        IMPORTANT: This method expects images in the same format as training data:
        - Float32 arrays z-score normalized (mean≈0, std≈1)
        - Value range: approximately [-5, +5]
        
        If working with raw uint8 images [0, 255], z-score normalization is applied:
            normalized = (image - image.mean()) / (image.std() + 1e-8)
        
        Args:
            image: Input image (file path, numpy array, or PIL Image)
            
        Returns:
            Preprocessed tensor ready for model input
        """
        # Load image if path is provided
        if isinstance(image, (str, Path)):
            image_path = Path(image)
            
            # Check if it's a pre-normalized .npy file
            if image_path.suffix == '.npy':
                image = np.load(image_path)
                # Expected to be (C, H, W) or (H, W, C) float32, already z-score normalized
            else:
                # Load as PIL Image (will need normalization)
                image = Image.open(image).convert('RGB')
        
        # Convert PIL Image to numpy array
        if isinstance(image, Image.Image):
            image = np.array(image)
            # This will be uint8 [0, 255] - needs z-score normalization!
            print("WARNING: Loading uint8 image. Applying z-score normalization on-the-fly.")
            print("For production use, pre-normalize your images to match training data format.")
            
            # Convert to float and apply z-score normalization
            image = image.astype(np.float32)
            mean = image.mean()
            std = image.std()
            image = (image - mean) / (std + 1e-8)
        
        # Ensure image is float32
        if image.dtype != np.float32:
            image = image.astype(np.float32)
        
        # Handle grayscale images (duplicate to 3 channels)
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1)
        
        # Apply transforms (resize + tensor conversion only, no additional normalization)
        transformed = self.transform(image=image)
        tensor = transformed['image']
        
        # Add batch dimension
        tensor = tensor.unsqueeze(0)
        
        return tensor
    
    @torch.no_grad()
    def predict(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        return_probability: bool = True
    ) -> Union[float, int]:
        """
        Make prediction on a single image
        
        Args:
            image: Input image (file path, numpy array, or PIL Image)
            return_probability: If True, return probability. If False, return class (0 or 1)
            
        Returns:
            Prediction probability (0-1) or class label (0 or 1)
        """
        # Preprocess
        tensor = self.preprocess_image(image).to(self.device)
        
        # Runtime assertion: verify input is in expected normalized range
        input_min, input_max = tensor.min().item(), tensoz-score normalized range
        input_min, input_max = tensor.min().item(), tensor.max().item()
        input_mean = tensor.mean().item()
        
        # Expected for z-score normalized data: mean≈0, range approximately [-5, +5]
        if input_min < -6 or input_max > 6:
            print(f"WARNING: Input tensor range [{input_min:.3f}, {input_max:.3f}] is outside expected bounds [-6, +6].")
            print("This may indicate a normalization mismatch. Expected z-score normalized range ~[-5, +5].")
        
        if abs(input_mean) > 1.0:
            print(f"WARNING: Input tensor mean {input_mean:.3f} is far from 0.")
            print("Expected z-score normalized data with mean≈0
        # Safety check for NaN values
        if torch.isnan(tensor).any():
            raise ValueError("NaN detected in input tensor. Check preprocessing pipeline.")
        
        # Inference
        logits = self.model(tensor)
        probability = torch.sigmoid(logits).item()
        
        if return_probability:
            return probability
        else:
            return int(probability > 0.5)
    
    @torch.no_grad()
    def predict_batch(
        self,
        images: list,
        return_probability: bool = True
    ) -> list:
        """
        Make predictions on a batch of images
        
        Args:
            images: List of images (file paths, numpy arrays, or PIL Images)
            return_probability: If True, return probabilities. If False, return classes
            
        Returns:
            List of predictions
        """
        predictions = []
        
        for image in images:
            pred = self.predict(image, return_probability=return_probability)
            predictions.append(pred)
        
        return predictions
    
    def get_prediction_with_confidence(
        self,
        image: Union[str, Path, np.ndarray, Image.Image]
    ) -> Tuple[str, float]:
        """
        Get human-readable prediction with confidence
        
        Args:
            image: Input image
            
        Returns:
            Tuple of (prediction_label, confidence)
        """
        probability = self.predict(image, return_probability=True)
        
        # Determine label and confidence
        if probability > 0.5:
            label = "Tumor"
            confidence = probability
        else:
            label = "No Tumor"
            confidence = 1.0 - probability
        
        return label, confidence


def load_inference_model(
    model_path: str,
    model_name: str = "BaselineResNet34",
    device: Optional[str] = None
) -> BrainTumorInference:
    """
    Convenience function to load inference model
    
    Args:
        model_path: Path to model checkpoint
        model_name: Model architecture name
        device: Device to run on (None for auto-detect)
        
    Returns:
        BrainTumorInference instance
    """
    return BrainTumorInference(
        model_path=model_path,
        model_name=model_name,
        device=device
    )


if __name__ == "__main__":
    """
    Example usage:
    python -m src.app.inference
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Run inference on brain MRI images')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--model-name', type=str, default='BaselineResNet34',
                       choices=['BaselineResNet34', 'TumorNet34Bayes'],
                       help='Model architecture')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Load model
    print("Loading model...")
    inference = load_inference_model(
        model_path=args.model,
        model_name=args.model_name,
        device=args.device
    )
    
    # Make prediction
    print(f"\nProcessing image: {args.image}")
    label, confidence = inference.get_prediction_with_confidence(args.image)
    
    print(f"\n{'='*50}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2%}")
    print(f"{'='*50}")

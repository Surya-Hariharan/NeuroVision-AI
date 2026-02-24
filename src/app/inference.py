"""
Inference module for brain tumor classification

Handles model loading and prediction for deployment.
Independent of training code and datasets.
"""

import os
import sys
import time
from pathlib import Path
from typing import Union, Tuple, Optional, Dict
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
        
        # Load model (DO NOT set to eval mode here - controlled per prediction)
        self.model = self._load_model()
        
        # Load MC Dropout configuration from environment variables
        self.mc_dropout_samples = int(os.getenv('MC_DROPOUT_SAMPLES', '20'))
        self.uncertainty_threshold = float(os.getenv('UNCERTAINTY_THRESHOLD', '0.45'))
        
        # Setup preprocessing
        self.transform = self._get_inference_transforms()
        
        # Validate dropout layers exist
        self._validate_dropout_layers()
        
        print(f"Model loaded: {self.model_path} | Device: {self.device} | Architecture: {self.model_name}")
        print(f"MC Dropout config: samples={self.mc_dropout_samples}, uncertainty_threshold={self.uncertainty_threshold}")
    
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
    
    def _validate_dropout_layers(self):
        """Validate that model has dropout layers for MC Dropout"""
        dropout_count = sum(1 for m in self.model.modules() if isinstance(m, nn.Dropout))
        if dropout_count == 0:
            print(f"WARNING: No dropout layers found in model. MC Dropout will not provide uncertainty estimates.")
        else:
            print(f"Found {dropout_count} dropout layer(s) for MC Dropout uncertainty estimation.")
    
    def _freeze_batchnorm(self):
        """Freeze BatchNorm layers to eval mode while keeping dropout active"""
        for module in self.model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                module.eval()
    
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
            image = np.array(image).astype(np.float32)
            # Apply z-score normalization for uint8 images
            image = (image - image.mean()) / (image.std() + 1e-8)
        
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
    
    def predict(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        use_mc_dropout: bool = False,
        return_probability: bool = True,
        return_uncertainty: bool = False
    ) -> Union[float, int, Dict]:
        """
        Make prediction on a single image with optional MC Dropout uncertainty
        
        Args:
            image: Input image (file path, numpy array, or PIL Image)
            use_mc_dropout: If True, use MC Dropout for uncertainty estimation
            return_probability: If True, return probability. If False, return class (0 or 1)
            return_uncertainty: If True, return full uncertainty dict (only with use_mc_dropout=True)
            
        Returns:
            - If return_uncertainty=True: Dictionary with prediction, uncertainty, and metadata
            - Elif return_probability=True: Prediction probability (0-1)
            - Else: Class label (0 or 1)
        """
        # Preprocess
        tensor = self.preprocess_image(image).to(self.device)
        
        # Validate input range (z-score normalized: mean≈0, range≈[-5, +5])
        input_min, input_max, input_mean = tensor.min().item(), tensor.max().item(), tensor.mean().item()
        if input_min < -6 or input_max > 6 or abs(input_mean) > 1.0:
            print(f"WARNING: Input tensor may have normalization mismatch. Range: [{input_min:.2f}, {input_max:.2f}], Mean: {input_mean:.2f}")
        
        # Safety check for NaN values
        if torch.isnan(tensor).any():
            raise ValueError("NaN detected in input tensor. Check preprocessing pipeline.")
        
        # Choose inference mode
        if use_mc_dropout:
            result = self._predict_mc_dropout(tensor, return_uncertainty)
        else:
            result = self._predict_deterministic(tensor)
        
        # Format output
        if return_uncertainty and use_mc_dropout:
            return result  # Full dict
        elif return_probability:
            return result if isinstance(result, float) else result['probability']
        else:
            prob = result if isinstance(result, float) else result['probability']
            return int(prob > 0.5)
    
    @torch.no_grad()
    def _predict_deterministic(self, tensor: torch.Tensor) -> float:
        """
        Standard deterministic inference (dropout disabled)
        
        Args:
            tensor: Preprocessed input tensor (1, C, H, W)
            
        Returns:
            Prediction probability
        """
        self.model.eval()  # Disable dropout
        
        start_time = time.perf_counter()
        logits = self.model(tensor)
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        probability = torch.sigmoid(logits).item()
        
        return probability
    
    @torch.no_grad()
    def _predict_mc_dropout(self, tensor: torch.Tensor, return_full_dict: bool = False) -> Union[float, Dict]:
        """
        MC Dropout inference with uncertainty estimation (batched for efficiency)
        
        Args:
            tensor: Preprocessed input tensor (1, C, H, W)
            return_full_dict: If True, return full uncertainty dictionary
            
        Returns:
            If return_full_dict: Dictionary with prediction, uncertainty, and metadata
            Else: Mean probability
        """
        # Set model to train mode to enable dropout
        self.model.train()
        # But freeze BatchNorm layers to prevent statistics updates
        self._freeze_batchnorm()
        
        start_time = time.perf_counter()
        
        # BATCHED MC DROPOUT: Repeat input tensor for all MC samples
        # Shape: (mc_samples, C, H, W)
        tensor_mc = tensor.repeat(self.mc_dropout_samples, 1, 1, 1)
        
        # Single batched forward pass (efficient!)
        logits_mc = self.model(tensor_mc)  # (mc_samples, 1)
        probs_mc = torch.sigmoid(logits_mc).squeeze(1)  # (mc_samples,)
        
        # Compute statistics
        mean_prob = probs_mc.mean().item()
        variance = probs_mc.var().item()
        std = probs_mc.std().item()
        
        # Compute predictive entropy: H[y|x] = -Σ p(y|x) log p(y|x)
        # For binary classification: H = -p*log(p) - (1-p)*log(1-p)
        eps = 1e-8
        mean_prob_clamped = torch.clamp(probs_mc.mean(), eps, 1 - eps)
        entropy = -(mean_prob_clamped * torch.log(mean_prob_clamped) + 
                   (1 - mean_prob_clamped) * torch.log(1 - mean_prob_clamped)).item()
        
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        # Safety check: Ensure entropy is non-zero (validates MC dropout is active)
        if std < 1e-6:
            print(f"WARNING: MC Dropout std is near zero ({std:.6f}). Dropout may not be active!")
        
        # Uncertainty rejection logic
        rejected = entropy > self.uncertainty_threshold
        
        if rejected:
            prediction_label = "uncertain"
        else:
            prediction_label = "tumor" if mean_prob > 0.5 else "non_tumor"
        
        if not return_full_dict:
            return mean_prob
        
        # Return full uncertainty information
        return {
            'probability': mean_prob,
            'prediction': prediction_label,
            'variance': variance,
            'std': std,
            'entropy': entropy,
            'rejected': rejected,
            'mc_samples': self.mc_dropout_samples,
            'uncertainty_threshold': self.uncertainty_threshold,
            'latency_ms': latency_ms,
            'mode': 'mc_dropout'
        }
    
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

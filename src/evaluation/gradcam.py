"""
Grad-CAM++ for Visual Explanations

Provides visual explanations for CNN predictions using Grad-CAM++,
an improved version of Grad-CAM with better localization for multiple objects.

Reference:
    Chattopadhay et al. "Grad-CAM++: Generalized Gradient-Based Visual
    Explanations for Deep Convolutional Networks" (2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class GradCAMpp:
    """
    Grad-CAM++ for visual explanation of CNN predictions
    
    Generates class activation maps (CAMs) showing which regions of input
    images are most important for the model's prediction.
    
    Grad-CAM++ improves upon Grad-CAM by:
        - Better localization for multiple occurrences
        - Weighted combination of gradients (not just global average)
        - More robust to network depth
    
    Args:
        model: PyTorch model
        target_layer: Name of layer to hook (e.g., 'layer4')
    """
    
    def __init__(self, model: nn.Module, target_layer: str = "layer4"):
        self.model = model
        self.model.eval()
        
        # Get target layer
        self.target_layer = dict([*self.model.named_modules()])[target_layer]
        
        # Storage for activations and gradients
        self.activations = None
        self.gradients = None
        
        # Register hooks
        self._fh = self.target_layer.register_forward_hook(self._forward_hook)
        self._bh = self.target_layer.register_full_backward_hook(self._backward_hook)
    
    def _forward_hook(self, module, inp, out):
        """Hook to capture forward activations"""
        self.activations = out.detach()
    
    def _backward_hook(self, module, grad_in, grad_out):
        """Hook to capture backward gradients"""
        self.gradients = grad_out[0].detach()
    
    def generate(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Generate Grad-CAM++ heatmap
        
        Args:
            logits: Model output logits (B, 1) - must call after forward pass
            
        Returns:
            cam: Class activation map (B, H, W) normalized to [0, 1]
        """
        # Ensure hooks captured activations and gradients
        assert self.activations is not None, "No activations captured"
        assert self.gradients is not None, "No gradients captured"
        
        # Get spatial dimensions
        grads = self.gradients  # (B, C, H, W)
        acts = self.activations  # (B, C, H, W)
        B, C, H, W = acts.shape
        
        # Compute second and third order gradients for Grad-CAM++
        grads_power_2 = grads ** 2
        grads_power_3 = grads_power_2 * grads
        
        # Calculate alpha weights (Equation 7 in paper)
        # α^c_k = (∂²y^c/∂A^k²) / (2·∂²y^c/∂A^k² + Σ(A^k · ∂³y^c/∂A^k³))
        sum_spatial = torch.sum(acts * grads_power_3, dim=(2, 3), keepdim=True)
        denominator = 2 * grads_power_2 + sum_spatial
        
        # Avoid division by zero
        denominator = torch.where(
            denominator != 0,
            denominator,
            torch.ones_like(denominator)
        )
        
        alpha = grads_power_2 / denominator  # (B, C, H, W)
        
        # Weighted ReLU of gradients (Equation 8)
        # w^c_k = Σ(α^c_k · ReLU(∂y^c/∂A^k))
        weights = torch.relu(alpha * torch.relu(grads))  # (B, C, H, W)
        weights = weights.sum(dim=(2, 3))  # (B, C)
        
        # Linear combination of activation maps (Equation 9)
        # L^c_Grad-CAM++ = ReLU(Σ(w^c_k · A^k))
        cam = (weights.unsqueeze(-1).unsqueeze(-1) * acts).sum(dim=1)  # (B, H, W)
        cam = torch.relu(cam)
        
        # Normalize to [0, 1]
        cam = self._normalize_cam(cam)
        
        return cam
    
    def generate_cam(self, x: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        """
        Generate Grad-CAM++ heatmap (convenience method)
        
        Performs forward pass, backward pass, and generates CAM in one call.
        
        Args:
            x: Input tensor (B, C, H, W)
            target_class: Target class index (None for highest prediction)
            
        Returns:
            cam: Class activation map (H, W) as numpy array in [0, 1]
        """
        # Forward pass
        logits = self.model(x)
        if isinstance(logits, tuple):
            logits = logits[0]
        
        # Determine target class
        if target_class is None:
            target_class = logits.argmax(dim=1).item() if logits.shape[1] > 1 else 0
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass for binary classification
        if logits.shape[1] == 1:
            # For binary classification with single output
            score = logits[:, 0]
        else:
            # For multi-class
            score = logits[:, target_class]
        
        score.backward()
        
        # Generate CAM
        cam = self.generate(logits)
        
        # Resize to input size
        cam_resized = F.interpolate(
            cam.unsqueeze(1),
            size=(x.shape[2], x.shape[3]),
            mode='bilinear',
            align_corners=False
        ).squeeze(1)
        
        # Return as numpy array
        return cam_resized[0].cpu().numpy()
    
    @staticmethod
    def _normalize_cam(cam: torch.Tensor) -> torch.Tensor:
        """
        Normalize CAM to [0, 1] range
        
        Args:
            cam: Raw CAM (B, H, W)
            
        Returns:
            Normalized CAM (B, H, W)
        """
        # Min-max normalization per sample
        B = cam.shape[0]
        cam_flat = cam.view(B, -1)
        
        # Get min and max per sample
        cam_min = cam_flat.min(dim=1, keepdim=True)[0].unsqueeze(-1)
        cam_max = cam_flat.max(dim=1, keepdim=True)[0].unsqueeze(-1)
        
        # Normalize
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        
        return cam
    
    def remove(self):
        """Remove hooks"""
        self._fh.remove()
        self._bh.remove()
    
    def __del__(self):
        """Cleanup hooks on deletion"""
        try:
            self.remove()
        except:
            pass


def apply_colormap(
    cam: np.ndarray,
    colormap: int = 2  # cv2.COLORMAP_JET
) -> np.ndarray:
    """
    Apply colormap to CAM
    
    Args:
        cam: Grayscale CAM (H, W) in [0, 1]
        colormap: OpenCV colormap code
        
    Returns:
        Colored CAM (H, W, 3) in [0, 255]
    """
    try:
        import cv2
        cam_uint8 = (cam * 255).astype(np.uint8)
        colored_cam = cv2.applyColorMap(cam_uint8, colormap)
        return colored_cam
    except ImportError:
        # Fallback: simple red-yellow colormap
        colored = np.zeros((*cam.shape, 3), dtype=np.uint8)
        colored[..., 0] = (cam * 255).astype(np.uint8)  # Red channel
        colored[..., 1] = (cam * 128).astype(np.uint8)  # Green channel
        return colored


def overlay_cam_on_image(
    image: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.5
) -> np.ndarray:
    """
    Overlay CAM on original image
    
    Args:
        image: Original image (H, W, 3) in [0, 255]
        cam: CAM heatmap (H, W) in [0, 1]
        alpha: Blending factor (0 = only image, 1 = only CAM)
        
    Returns:
        Blended image (H, W, 3) in [0, 255]
    """
    try:
        import cv2
        # Resize CAM to image size
        H, W = image.shape[:2]
        cam_resized = cv2.resize(cam, (W, H))
        
        # Apply colormap
        colored_cam = apply_colormap(cam_resized)
        
        # Blend
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        blended = cv2.addWeighted(image, 1 - alpha, colored_cam, alpha, 0)
        return blended
    
    except ImportError:
        print("Warning: OpenCV not available, returning original image")
        return image


class GuidedBackprop:
    """
    Guided Backpropagation for visualization
    
    Generates high-resolution visualization by only backpropagating
    positive gradients through ReLU layers.
    
    Args:
        model: PyTorch model
    """
    
    def __init__(self, model: nn.Module):
        self.model = model
        self.model.eval()
        self.hooks = []
        self._register_hooks()
    
    def _register_hooks(self):
        """Register hooks on all ReLU layers"""
        def backward_hook(module, grad_in, grad_out):
            # Only propagate positive gradients
            return (torch.clamp(grad_in[0], min=0.0),)
        
        for module in self.model.modules():
            if isinstance(module, nn.ReLU):
                hook = module.register_backward_hook(backward_hook)
                self.hooks.append(hook)
    
    def generate(self, x: torch.Tensor, target_class: int = 0) -> np.ndarray:
        """
        Generate guided backprop visualization
        
        Args:
            x: Input image (1, C, H, W)
            target_class: Target class index
            
        Returns:
            Gradient visualization (H, W, C)
        """
        x.requires_grad = True
        
        # Forward pass
        output = self.model(x)
        if isinstance(output, tuple):
            output = output[0]
        
        # Backward pass
        self.model.zero_grad()
        output[0, target_class].backward()
        
        # Get gradients
        gradients = x.grad.data.cpu().numpy()[0]
        gradients = np.transpose(gradients, (1, 2, 0))
        
        # Normalize
        gradients = np.maximum(gradients, 0)
        gradients = gradients / (gradients.max() + 1e-8)
        
        return gradients
    
    def remove(self):
        """Remove hooks"""
        for hook in self.hooks:
            hook.remove()
    
    def __del__(self):
        """Cleanup"""
        try:
            self.remove()
        except:
            pass

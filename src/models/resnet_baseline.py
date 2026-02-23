"""
Baseline ResNet34 for 2D Brain Tumor Detection

Standard ResNet34 implementation serving as deterministic baseline.
Prepared for modular extensions (Bayesian layers, attention mechanisms).

Architecture:
    - ResNet34 backbone (ImageNet pretrained)
    - Global average pooling
    - Fully connected classifier with dropout
    - Binary classification output (tumor detection)

Key features:
    - No Bayesian components (deterministic baseline)
    - Optional MC Dropout for uncertainty estimation
    - Feature extraction support
    - Clean interface for extension
"""

import torch
import torch.nn as nn
import torchvision.models as tv


class BaselineResNet34(nn.Module):
    """
    Baseline ResNet34 for brain tumor tissue detection
    
    Standard ResNet34 backbone with custom classifier head.
    Serves as deterministic baseline for comparison with advanced models.
    
    Args:
        in_channels: Number of input channels (default: 3 for 3-slice stacking)
        num_classes: Number of output classes (default: 1 for binary classification)
        dropout_p: Dropout probability for classifier (default: 0.4)
        freeze_backbone: Freeze ResNet backbone weights (default: False)
        pretrained: Use ImageNet pretrained weights (default: True)
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        dropout_p: float = 0.4,
        freeze_backbone: bool = False,
        pretrained: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.dropout_p = dropout_p
        
        # Load pretrained ResNet34
        if pretrained:
            weights = tv.ResNet34_Weights.IMAGENET1K_V1
            base = tv.resnet34(weights=weights)
        else:
            base = tv.resnet34(weights=None)
        
        # Extract backbone components (everything except fc layer)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        
        # ResNet stages
        self.layer1 = base.layer1  # (64, H/4, W/4)
        self.layer2 = base.layer2  # (128, H/8, W/8)
        self.layer3 = base.layer3  # (256, H/16, W/16)
        self.layer4 = base.layer4  # (512, H/32, W/32)
        
        # Global pooling
        self.avgpool = base.avgpool
        
        # Optionally freeze backbone for fine-tuning
        if freeze_backbone:
            for param in self.parameters():
                param.requires_grad = False
        
        # Custom classifier head (always trainable)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_p),
            
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout_p),
            
            nn.Linear(128, num_classes)
        )
        
        # Initialize classifier weights
        self._init_classifier()
    
    def _init_classifier(self):
        """Initialize classifier layer weights"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input images (B, C, H, W) where C=3 (3-slice stacking)
            
        Returns:
            logits: Classification logits (B, num_classes)
        """
        # Debug assertion: check for NaN in input (only during training)
        if self.training and torch.isnan(x).any():
            raise ValueError(
                f"NaN detected in input tensor. "
                f"Input shape: {x.shape}, min: {x.min():.3f}, max: {x.max():.3f}. "
                f"This likely indicates a normalization mismatch or corrupted data."
            )
        
        # Stem (initial downsampling)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # ResNet stages
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # (B, 512, H/32, W/32)
        
        # Global average pooling
        x = self.avgpool(x)  # (B, 512, 1, 1)
        x = torch.flatten(x, 1)  # (B, 512)
        
        # Classification
        logits = self.classifier(x)  # (B, num_classes)
        
        return logits
    
    def extract_features(self, x):
        """
        Extract feature representations before classifier
        
        Useful for:
            - Transfer learning
            - Feature visualization
            - Embedding analysis
        
        Args:
            x: Input images (B, C, H, W)
            
        Returns:
            features: Feature vector (B, 512)
        """
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # ResNet stages
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Global pooling
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        return x
    
    def freeze_backbone(self):
        """Freeze all backbone weights (for fine-tuning)"""
        for name, param in self.named_parameters():
            if 'classifier' not in name:
                param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze all weights"""
        for param in self.parameters():
            param.requires_grad = True
    
    def get_num_params(self):
        """Get number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def __repr__(self):
        return (
            f"BaselineResNet34(\n"
            f"  in_channels={self.in_channels},\n"
            f"  num_classes={self.num_classes},\n"
            f"  dropout_p={self.dropout_p},\n"
            f"  trainable_params={self.get_num_params():,}\n"
            f")"
        )


def create_baseline_resnet34(
    num_classes: int = 1,
    dropout_p: float = 0.4,
    pretrained: bool = True
) -> BaselineResNet34:
    """
    Factory function to create BaselineResNet34 model
    
    Args:
        num_classes: Number of output classes
        dropout_p: Dropout probability
        pretrained: Use ImageNet pretrained weights
        
    Returns:
        Initialized BaselineResNet34 model
    """
    model = BaselineResNet34(
        in_channels=3,
        num_classes=num_classes,
        dropout_p=dropout_p,
        freeze_backbone=False,
        pretrained=pretrained
    )
    
    return model


if __name__ == '__main__':
    """Test model instantiation"""
    model = create_baseline_resnet34()
    print(model)
    
    # Test forward pass
    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {logits.shape}")
    
    # Test feature extraction
    features = model.extract_features(x)
    print(f"Feature shape: {features.shape}")

"""
Baseline ResNet34 for Brain Tumor Classification

Standard ResNet34 implementation for comparison with Bayesian variant.
Uses identical data pipeline and training setup for fair comparison.
"""

import torch
import torch.nn as nn
import torchvision.models as tv


class BaselineResNet34(nn.Module):
    """
    Baseline ResNet34 Classifier
    
    Standard ResNet34 backbone with:
        - ImageNet pretrained weights
        - Global average pooling
        - Fully connected classifier with dropout
        - No Bayesian components
        - No attention mechanisms
        - No uncertainty quantification
        
    This serves as a baseline for comparison with TumorNet34Bayes.
    
    Args:
        dropout_p: Dropout probability for classifier
        num_classes: Number of output classes (1 for binary classification)
        freeze_backbone: Whether to freeze backbone weights
    """
    
    def __init__(self, dropout_p=0.4, num_classes=1, freeze_backbone=False):
        super().__init__()
        
        # Load pretrained ResNet34
        base = tv.resnet34(weights=tv.ResNet34_Weights.IMAGENET1K_V1)
        
        # Extract backbone (everything except fc layer)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        
        self.avgpool = base.avgpool
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.parameters():
                param.requires_grad = False
        
        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_p),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_p),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input images (B, 3, 224, 224)
            
        Returns:
            logits: Classification logits (B, num_classes)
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
        
        # Pooling and classification
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)
        
        return logits
    
    def extract_features(self, x):
        """
        Extract feature representations before classifier
        
        Args:
            x: Input images (B, 3, 224, 224)
            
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
        
        # Pooling
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        return x

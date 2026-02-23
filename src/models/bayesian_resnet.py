"""
Bayesian ResNet34 for Brain Tumor Classification

This module implements a ResNet34 backbone enhanced with:
- Variational Bayesian convolutional layers for epistemic uncertainty
- Spatial multi-head attention with positional encoding
- Cross-scale feature fusion
- Dual-head output: classification logits + aleatoric uncertainty

Reference:
    - Blundell et al. "Weight Uncertainty in Neural Networks" (2015)
    - Vaswani et al. "Attention Is All You Need" (2017)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv


class VBConv2d(nn.Module):
    """
    Variational Bayesian Convolutional Layer
    
    Implements Bayes by Backprop with Gaussian weight posterior q(w|μ,ρ)
    and Gaussian prior p(w|0,σ). Uses reparameterization trick for gradients.
    
    Args:
        in_ch: Input channels
        out_ch: Output channels
        kernel_size: Convolution kernel size
        stride: Convolution stride
        padding: Padding size
        dilation: Dilation rate
        groups: Number of groups for group convolution
        bias: Whether to include bias parameters
        prior_sigma: Standard deviation of weight prior
    """
    
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0, 
                 dilation=1, groups=1, bias=True, prior_sigma=1.0):
        super().__init__()
        self.in_ch, self.out_ch = in_ch, out_ch
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        
        # Weight parameters: mean and rho (unconstrained variance parameter)
        self.weight_mu = nn.Parameter(
            torch.Tensor(out_ch, in_ch // groups, *self.kernel_size).normal_(0, 0.02)
        )
        self.weight_rho = nn.Parameter(
            torch.Tensor(out_ch, in_ch // groups, *self.kernel_size).fill_(-3.0)
        )
        
        # Prior parameters (fixed)
        self.register_buffer('prior_mu', torch.zeros_like(self.weight_mu))
        self.register_buffer('prior_sigma', torch.ones_like(self.weight_mu) * prior_sigma)
        
        # Convolution parameters
        self.groups = groups
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        
        # Bias parameters
        if bias:
            self.bias_mu = nn.Parameter(torch.zeros(out_ch))
            self.bias_rho = nn.Parameter(torch.ones(out_ch) * -3.0)
            self.register_buffer('bias_prior_mu', torch.zeros_like(self.bias_mu))
            self.register_buffer('bias_prior_sigma', torch.ones_like(self.bias_mu) * prior_sigma)
        else:
            self.bias_mu = None
            self.bias_rho = None
            self.bias_prior_mu = None
            self.bias_prior_sigma = None
        
        self._kl = 0.0

    def _sample(self, mu, rho):
        """Sample from posterior using reparameterization trick"""
        sigma = torch.log1p(torch.exp(rho))  # Softplus to ensure positivity
        eps = torch.randn_like(mu)
        return mu + sigma * eps, sigma

    def forward(self, x):
        """
        Forward pass with weight sampling and KL computation
        
        Args:
            x: Input tensor (B, C_in, H, W)
            
        Returns:
            Output tensor (B, C_out, H', W')
        """
        # Sample weights
        if self.training:
            w, w_sigma = self._sample(self.weight_mu, self.weight_rho)
        else:
            w = self.weight_mu
            w_sigma = torch.log1p(torch.exp(self.weight_rho))
        
        # Sample bias
        b = None
        if self.bias_mu is not None:
            if self.training:
                b, b_sigma = self._sample(self.bias_mu, self.bias_rho)
            else:
                b = self.bias_mu
                b_sigma = torch.log1p(torch.exp(self.bias_rho))
        
        # Convolution with sampled weights
        out = F.conv2d(x, w, b, stride=self.stride, padding=self.padding, 
                      dilation=self.dilation, groups=self.groups)
        
        # Compute KL divergence
        w_kl = self._kl_gaussian(w, w_sigma, self.prior_mu, self.prior_sigma)
        if self.bias_mu is not None:
            b_kl = self._kl_gaussian(b, b_sigma, self.bias_prior_mu, self.bias_prior_sigma)
        else:
            b_kl = torch.tensor(0.0, device=x.device)
        
        self._kl = w_kl + b_kl
        return out

    @staticmethod
    def _kl_gaussian(q_mu, q_sigma, p_mu, p_sigma, eps=1e-8):
        """KL divergence between two Gaussians: KL(q||p)"""
        term = torch.log((p_sigma + eps) / (q_sigma + eps)) + \
               (q_sigma**2 + (q_mu - p_mu)**2) / (2 * (p_sigma**2 + eps)) - 0.5
        return term.sum()

    def kl_loss(self):
        """Return accumulated KL divergence from last forward pass"""
        return self._kl


def sinusoidal_position_encoding_2d(h, w, c, device):
    """
    Generate 2D sinusoidal positional encodings
    
    Uses separate sine/cosine encodings for x and y coordinates,
    similar to Transformer positional encodings but in 2D.
    
    Args:
        h: Height of feature map
        w: Width of feature map
        c: Number of channels (must be even)
        device: Torch device
        
    Returns:
        Positional encoding tensor (1, c, h, w)
    """
    if c % 2 != 0:
        c = c + 1  # Pad to even
    
    # Generate position indices
    y_pos = torch.arange(h, device=device).unsqueeze(1).repeat(1, w)
    x_pos = torch.arange(w, device=device).unsqueeze(0).repeat(h, 1)
    
    # Generate frequency bands
    div = torch.exp(torch.arange(0, c // 2, device=device) * (-math.log(10000.0) / (c // 2)))
    
    # Compute encodings
    pe_x = torch.zeros(h, w, c // 2, device=device)
    pe_y = torch.zeros(h, w, c // 2, device=device)
    pe_x[..., 0::2] = torch.sin(x_pos.unsqueeze(-1) * div[0::2])
    pe_x[..., 1::2] = torch.cos(x_pos.unsqueeze(-1) * div[1::2])
    pe_y[..., 0::2] = torch.sin(y_pos.unsqueeze(-1) * div[0::2])
    pe_y[..., 1::2] = torch.cos(y_pos.unsqueeze(-1) * div[1::2])
    
    # Concatenate x and y encodings
    pe = torch.cat([pe_x, pe_y], dim=-1)
    return pe.permute(2, 0, 1).unsqueeze(0)


class SpatialMHAttention(nn.Module):
    """
    Spatial Multi-Head Self-Attention for 2D Feature Maps
    
    Applies attention over spatial locations (H×W tokens) with:
    - Sinusoidal positional encoding
    - Multi-head mechanism
    - Gated residual connection
    
    Args:
        in_ch: Number of input channels
        heads: Number of attention heads
    """
    
    def __init__(self, in_ch, heads=4):
        super().__init__()
        assert in_ch % heads == 0, "in_ch must be divisible by heads"
        
        self.heads = heads
        self.q = nn.Conv2d(in_ch, in_ch, kernel_size=1)
        self.k = nn.Conv2d(in_ch, in_ch, kernel_size=1)
        self.v = nn.Conv2d(in_ch, in_ch, kernel_size=1)
        self.proj = nn.Conv2d(in_ch, in_ch, kernel_size=1)
        self.norm = nn.BatchNorm2d(in_ch)
        
        # Gating mechanism for adaptive residual
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, in_ch // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch // 4, in_ch, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Output tensor (B, C, H, W)
        """
        B, C, H, W = x.shape
        
        # Add positional encoding
        pe = sinusoidal_position_encoding_2d(H, W, C, x.device)
        x_pe = x + pe
        
        # Generate Q, K, V and reshape for multi-head attention
        q = self.q(x_pe).view(B, self.heads, C // self.heads, H * W)
        k = self.k(x_pe).view(B, self.heads, C // self.heads, H * W)
        v = self.v(x).view(B, self.heads, C // self.heads, H * W)
        
        # Compute attention scores
        attn = torch.einsum('bhdk,bhdn->bhkn', q, k) / math.sqrt(C // self.heads)
        attn = F.softmax(attn, dim=-1)
        
        # Apply attention to values
        out = torch.einsum('bhkn,bhdn->bhdk', attn, v).contiguous().view(B, C, H, W)
        out = self.proj(out)
        
        # Gated residual connection
        gate = self.gate(x)
        out = self.norm(x + gate * out)
        
        return out


class CrossScaleFusion(nn.Module):
    """
    Cross-Scale Feature Fusion Module
    
    Fuses features from multiple ResNet stages (layer2, layer3, layer4)
    with learnable weighting and attention refinement.
    
    Args:
        c2: Channels from layer2
        c3: Channels from layer3
        c4: Channels from layer4
        fused_ch: Output channels after fusion
    """
    
    def __init__(self, c2, c3, c4, fused_ch):
        super().__init__()
        self.proj2 = nn.Conv2d(c2, fused_ch, 1)
        self.proj3 = nn.Conv2d(c3, fused_ch, 1)
        self.proj4 = nn.Conv2d(c4, fused_ch, 1)
        
        # Learnable fusion weights
        self.alpha = nn.Parameter(torch.tensor([1.0]))
        self.beta = nn.Parameter(torch.tensor([1.0]))
        self.gamma = nn.Parameter(torch.tensor([1.0]))
        
        # Attention refinement
        self.sa = SpatialMHAttention(fused_ch, heads=4)

    def forward(self, f2, f3, f4):
        """
        Args:
            f2: Features from layer2 (B, c2, H, W)
            f3: Features from layer3 (B, c3, H/2, W/2)
            f4: Features from layer4 (B, c4, H/4, W/4)
            
        Returns:
            Fused features (B, fused_ch, H, W)
        """
        # Project to common dimension and upsample to layer2 size
        H, W = f2.shape[-2:]
        p2 = self.proj2(f2)
        p3 = F.interpolate(self.proj3(f3), size=(H, W), mode='bilinear', align_corners=False)
        p4 = F.interpolate(self.proj4(f4), size=(H, W), mode='bilinear', align_corners=False)
        
        # Learned weighted fusion
        weights = torch.softmax(torch.stack([self.alpha, self.beta, self.gamma]), dim=0)
        fused = weights[0] * p2 + weights[1] * p3 + weights[2] * p4
        
        # Attention refinement
        fused = self.sa(fused)
        
        return fused


class TumorNet34Bayes(nn.Module):
    """
    Bayesian ResNet34 for Brain Tumor Classification
    
    Architecture:
        - ResNet34 backbone (ImageNet pretrained)
        - Variational Bayesian convolutions in stem, layer3, layer4
        - Spatial multi-head attention after layer2, layer3, layer4
        - Cross-scale feature fusion
        - Dual pooling (GAP + GMP)
        - Classifier with MC Dropout
        - Aleatoric uncertainty head
        
    Args:
        dropout_p: Dropout probability for classifier
        num_classes: Number of output classes (1 for binary)
        
    Forward Returns:
        logits: Classification logits (B, num_classes)
        logvar: Aleatoric uncertainty (B, 1)
        kl_total: KL divergence for ELBO loss
    """
    
    def __init__(self, dropout_p=0.4, num_classes=1):
        super().__init__()
        
        # Load pretrained ResNet34
        base = tv.resnet34(weights=tv.ResNet34_Weights.IMAGENET1K_V1)
        
        # Replace stem with Bayesian conv
        self.stem_bayes = VBConv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.stem_bn = base.bn1
        self.stem_relu = base.relu
        self.stem_pool = base.maxpool
        
        # Copy ResNet layers
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        
        # Replace last conv in layer3 & layer4 with Bayesian
        self.layer3 = self._replace_last_conv_with_vb(base.layer3)
        self.layer4 = self._replace_last_conv_with_vb(base.layer4)
        
        # Channel dimensions
        c2, c3, c4 = 128, 256, 512
        
        # Spatial attention modules
        self.att2 = SpatialMHAttention(c2, heads=4)
        self.att3 = SpatialMHAttention(c3, heads=4)
        self.att4 = SpatialMHAttention(c4, heads=4)
        
        # Cross-scale fusion
        self.fuse = CrossScaleFusion(c2, c3, c4, fused_ch=256)
        self.mix = nn.Conv2d(256, 256, kernel_size=1)
        
        # Dual pooling
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        
        # Classifier with MC Dropout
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
        
        # Aleatoric uncertainty head
        self.aleatoric_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Tanh()  # Bounded output
        )

    @staticmethod
    def _replace_last_conv_with_vb(layer):
        """Replace last BasicBlock's conv2 with Bayesian conv"""
        blocks = []
        for i, b in enumerate(layer):
            if i == len(layer) - 1:
                vb = VBConv2d(
                    b.conv2.in_channels, 
                    b.conv2.out_channels,
                    kernel_size=3,
                    stride=b.conv2.stride,
                    padding=b.conv2.padding,
                    bias=(b.conv2.bias is not None)
                )
                b.conv2 = vb
            blocks.append(b)
        return nn.Sequential(*blocks)

    def forward(self, x):
        """
        Forward pass with uncertainty quantification
        
        Args:
            x: Input images (B, 3, 224, 224)
            
        Returns:
            logits: Classification logits (B, num_classes)
            logvar: Log-variance for aleatoric uncertainty (B, 1)
            kl_total: Total KL divergence from Bayesian layers
        """
        # Debug assertion: check for NaN in input (only during training)
        if self.training and torch.isnan(x).any():
            raise ValueError(
                f"NaN detected in input tensor. "
                f"Input shape: {x.shape}, min: {x.min():.3f}, max: {x.max():.3f}. "
                f"This likely indicates a normalization mismatch or corrupted data."
            )
        
        kl_total = 0.0
        
        # Stem with Bayesian conv
        x = self.stem_bayes(x)
        kl_total += self.stem_bayes.kl_loss()
        x = self.stem_bn(x)
        x = self.stem_relu(x)
        x = self.stem_pool(x)
        
        # ResNet body
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        
        x3 = self.layer3(x2)
        # Accumulate KL from Bayesian layers in layer3
        for m in self.layer3.modules():
            if isinstance(m, VBConv2d):
                kl_total += m.kl_loss()
        
        x4 = self.layer4(x3)
        # Accumulate KL from Bayesian layers in layer4
        for m in self.layer4.modules():
            if isinstance(m, VBConv2d):
                kl_total += m.kl_loss()
        
        # Apply attention
        x2 = self.att2(x2)
        x3 = self.att3(x3)
        x4 = self.att4(x4)
        
        # Cross-scale fusion
        fused = self.fuse(x2, x3, x4)
        fused = self.mix(fused)
        
        # Dual pooling
        gap = self.gap(fused).flatten(1)
        gmp = self.gmp(fused).flatten(1)
        feat = torch.cat([gap, gmp], dim=1)  # (B, 512)
        
        # Classification and uncertainty prediction
        logits = self.classifier(feat)
        logvar_raw = self.aleatoric_head(feat)
        logvar = torch.log1p(torch.exp(logvar_raw * 3.0)) - 1e-6
        
        return logits, logvar, kl_total

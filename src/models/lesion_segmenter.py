"""A RadImageNet ResNet50 encoder and a U-Net decoder for 2.5D BraTS segmentation.

Input: 12 channels, three adjacent axial slices for each of FLAIR, T1, T1ce and T2.
Output: logits for background, necrotic or nonenhancing core, edema and enhancing tumor.

The encoder is the pinned RadImageNet ResNet50. A learned 1x1 adapter maps the
12 MRI channels onto the three channels the encoder was pretrained on; it starts
as the mean over sequences of each neighboring slice. The decoder restores
resolution through skip connections at 1/16, 1/8, 1/4, 1/2 and full resolution,
so the final boundary is predicted at input resolution instead of being
upsampled from a coarse map. Two auxiliary heads provide deep supervision during
training only.
"""

from hashlib import file_digest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50


RADIMAGENET_SHA256 = "08629f7e7bd3e29b8ee9522ca3f65ce4d010a7ddf74f0ea3c7e3f3d0bbab0734"
ARCHITECTURE = "radimagenet-resnet50-unet-2.5d-v2"
INPUT_CHANNELS = 12
CLASSES = 4


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=True),
    )


class DecoderBlock(nn.Module):
    def __init__(self, channels, skip_channels, width):
        super().__init__()
        self.fuse = conv_block(channels + skip_channels, width)

    def forward(self, features, skip):
        features = F.interpolate(features, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((features, skip), dim=1))


class LesionSegmenter(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = resnet50(weights=None)
        self.encoder = nn.Sequential(*list(backbone.children())[:8])
        self.adapter = nn.Conv2d(INPUT_CHANNELS, 3, 1, bias=False)
        with torch.no_grad():
            self.adapter.weight.zero_()
            for neighbor in range(3):
                self.adapter.weight[neighbor, neighbor::3, 0, 0] = 0.25
        # Full-resolution features straight from the MRI channels, for the final boundary.
        self.input_skip = conv_block(INPUT_CHANNELS, 32)
        self.bridge = nn.Sequential(nn.Conv2d(2048, 256, 1, bias=False), nn.GroupNorm(8, 256), nn.ReLU(inplace=True))
        self.decode4 = DecoderBlock(256, 1024, 192)   # 1/16
        self.decode3 = DecoderBlock(192, 512, 128)    # 1/8
        self.decode2 = DecoderBlock(128, 256, 96)     # 1/4
        self.decode1 = DecoderBlock(96, 64, 64)       # 1/2
        self.decode0 = DecoderBlock(64, 32, 32)       # full resolution
        self.head = nn.Conv2d(32, CLASSES, 1)
        self.aux_heads = nn.ModuleList([nn.Conv2d(96, CLASSES, 1), nn.Conv2d(64, CLASSES, 1)])

    def initialize_encoder(self, path):
        with Path(path).open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()
        if digest != RADIMAGENET_SHA256:
            raise ValueError("RadImageNet checkpoint SHA-256 does not match the pinned release.")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(
            {name.removeprefix("backbone."): value for name, value in weights.items()},
            strict=True,
        )

    def train(self, mode=True):
        super().train(mode)
        # Keep the pretrained BatchNorm statistics: per-patient batches are too correlated
        # to estimate them reliably.
        for module in self.encoder.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, inputs, *, return_features=False, deep_supervision=False):
        stem = self.encoder[2](self.encoder[1](self.encoder[0](self.adapter(inputs))))
        stage1 = self.encoder[4](self.encoder[3](stem))
        stage2 = self.encoder[5](stage1)
        stage3 = self.encoder[6](stage2)
        features = self.encoder[7](stage3)
        decoded = self.decode4(self.bridge(features), stage3)
        eighth = self.decode3(decoded, stage2)
        quarter = self.decode2(eighth, stage1)
        half = self.decode1(quarter, stem)
        logits = self.head(self.decode0(half, self.input_skip(inputs)))
        if deep_supervision:
            return logits, [head(level) for head, level in zip(self.aux_heads, (quarter, half))]
        # Explanations target the 1/8 decoder stage: class-specific and four times finer than the encoder output.
        return (logits, eighth) if return_features else logits

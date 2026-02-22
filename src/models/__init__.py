"""Model architectures for brain tumor classification"""

from .bayesian_resnet import TumorNet34Bayes, VBConv2d
from .baseline_resnet import BaselineResNet34

__all__ = ['TumorNet34Bayes', 'VBConv2d', 'BaselineResNet34']

"""Training utilities and trainer class"""

from importlib import import_module

__all__ = [
    'Trainer',
    'FocalLoss',
    'WeightedBCELoss',
    'BayesianLoss',
    'create_loss_function',
    'compute_pos_weight',
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = ".trainer" if name == "Trainer" else ".losses"
    return getattr(import_module(module, __name__), name)

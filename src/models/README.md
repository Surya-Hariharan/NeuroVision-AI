# Model Directory

This directory contains trained model files for inference.

## Expected Files

Place your trained model checkpoint here:
- `model_v1.pt` or `model_v1.pth` - Baseline ResNet34 model
- `model_bayes.pt` - Bayesian ResNet34 model (if applicable)

## Training Models

To train a new model, use the training scripts in `src/training/`:

```bash
# Train baseline model
python -m src.training.train --config configs/baseline.yaml

# Train Bayesian model  
python -m src.training.train --config configs/default.yaml
```

Trained models will be saved to `checkpoints/` by default, which you can then copy here for deployment.

## For Deployment

The FastAPI server in `src/app/main.py` looks for models at:
- Default: `src/models/model_v1.pt`
- Custom: Set `MODEL_PATH` environment variable

**Note:** Model files (*.pt, *.pth) are excluded from version control via .gitignore.

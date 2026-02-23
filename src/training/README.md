# Training Module

This directory contains all training-related code for the NeuroVision AI project.

## ⚠️ Important: Training vs. Inference Separation

**This module is NOT required for production deployment or inference.**

- **For Training**: Use this module
- **For Inference/API**: Use `src/app/` module only

---

## 📂 Files

| File | Description |
|------|-------------|
| `train.py` | Main training script - entry point for model training |
| `trainer.py` | Training loop implementation with logging and checkpointing |
| `evaluate.py` | Model evaluation script on validation/test sets |
| `losses.py` | Loss functions (BCE, weighted BCE, etc.) |

---

## 🚀 Usage

### Training a Model

```bash
# Train baseline ResNet34 model
python -m src.training.train --config configs/baseline.yaml

# Train Bayesian ResNet34 model
python -m src.training.train --config configs/default.yaml

# Resume training from checkpoint
python -m src.training.train --config configs/baseline.yaml --resume path/to/checkpoint.pt
```

### Command Line Arguments

```bash
python -m src.training.train \
  --config CONFIG_FILE \     # YAML configuration file (required)
  --resume CHECKPOINT \       # Resume from checkpoint (optional)
  --device cuda \            # Device: 'cuda' or 'cpu' (optional)
  --seed 42                  # Random seed (optional)
```

---

## 📊 Requirements

### Data

Training requires the BraTS dataset:
- Place dataset in `data/raw/brats2021/`
- Run preprocessing: See `notebooks/2D/01_preprocessing.ipynb`
- Required files:
  - `data/processed/train/` - Training images (.npy files)
  - `data/processed/val/` - Validation images
  - `data/splits.json` - Train/val split information

### Dependencies

All required packages are in `requirements.txt`:
```bash
pip install -r requirements.txt
```

For production inference only, use `requirements-prod.txt` instead.

---

## ⚙️ Configuration

Training is controlled via YAML config files in `configs/`:

### `configs/baseline.yaml`
- Standard ResNet34 architecture
- Deterministic predictions
- Faster training

### `configs/default.yaml`
- Bayesian ResNet34 with uncertainty estimation
- Monte Carlo dropout
- Slower but provides confidence estimates

### Key Configuration Options

```yaml
# Model
model:
  name: BaselineResNet34  # or TumorNet34Bayes
  num_classes: 1
  dropout_p: 0.5

# Training
training:
  epochs: 50
  batch_size: 32
  learning_rate: 0.001
  
# Data
data:
  img_size: 224
  num_workers: 4
```

---

## 📈 Training Outputs

Training produces the following artifacts (all excluded from git):

```
checkpoints/
  └── experiment_name/
      ├── best_model.pt          # Best model by validation AUC
      ├── last_checkpoint.pt     # Latest checkpoint
      └── config.yaml            # Training configuration

logs/
  └── experiment_name.log        # Training logs

tensorboard_logs/
  └── experiment_name/           # TensorBoard logs (if enabled)
```

### Model Checkpoints

Checkpoint format:
```python
{
    'epoch': int,
    'model_state_dict': OrderedDict,
    'optimizer_state_dict': OrderedDict,
    'best_auc': float,
    'train_loss': float,
    'val_loss': float,
    'config': dict
}
```

---

## 🎯 Using Trained Models

After training, copy the best model to production:

```bash
# Copy trained model for inference
cp checkpoints/experiment_name/best_model.pt src/models/model_v1.pt

# Now you can use it with the API
python -m src.app.main
```

---

## 📊 Evaluation

Evaluate a trained model:

```bash
python -m src.training.evaluate \
  --model-path checkpoints/experiment_name/best_model.pt \
  --config configs/baseline.yaml \
  --split test
```

---

## 🔍 Key Features

### Trainer Class (`trainer.py`)

- Automatic checkpointing (best & last)
- Mixed precision training (AMP)
- Learning rate scheduling
- Early stopping
- Comprehensive logging
- Validation during training

### Loss Functions (`losses.py`)

- Binary Cross Entropy (BCE)
- Weighted BCE (for class imbalance)
- Automatic positive weight computation

---

## 🚫 NOT Used in Production

This entire module is **excluded from production deployments**:

- Training scripts are not needed for inference
- Dataset loading is not required for API
- Training dependencies can be excluded
- Only the trained model file (`.pt`) is needed

For production, see: `src/app/` and `DEPLOYMENT.md`

---

## 📚 Related Documentation

- **Model Architectures**: `src/models/README.md`
- **Data Processing**: `src/data/`
- **Deployment**: `DEPLOYMENT.md`
- **API Usage**: `src/app/`

---

## 🛠️ Troubleshooting

### CUDA Out of Memory
- Reduce `batch_size` in config
- Reduce `img_size`
- Use `fp16` mixed precision

### Training Too Slow
- Increase `num_workers` for data loading
- Use GPU if available
- Reduce data augmentation

### Poor Performance
- Check class balance (use weighted loss)
- Adjust learning rate
- Increase number of epochs
- Review data quality

---

## 💡 Tips

1. **Start with baseline**: Train `BaselineResNet34` first
2. **Monitor metrics**: Check TensorBoard or logs regularly
3. **Validate configuration**: Review config file before training
4. **Use checkpoints**: Always save and track checkpoints
5. **Document experiments**: Keep notes on what works

---

For more details, see the main project README.md

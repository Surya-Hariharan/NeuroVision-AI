"""
Inference script for brain tumor classification

Usage:
    python inference.py --config configs/default.yaml --checkpoint checkpoints/best.pth --input data/test_image.npy
    python inference.py --config configs/default.yaml --checkpoint checkpoints/best.pth --input data/test/ --output results/predictions.json
"""

import argparse
import yaml
import torch
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple

from src.models import TumorNet34Bayes, BaselineResNet34
from src.uncertainty import MCDropoutInference
from src.evaluation import GradCAMpp
from src.data.augmentation import get_val_transforms
from src.utils import setup_logger


def load_config(config_path: str) -> dict:
    """Load YAML configuration"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_model(config: dict, checkpoint_path: str, device: str):
    """Load trained model"""
    model_name = config['model']['name']
    num_classes = config['model']['num_classes']
    dropout_p = config['model'].get('dropout_p', 0.4)
    
    if model_name == 'TumorNet34Bayes':
        model = TumorNet34Bayes(
            num_classes=num_classes,
            pretrained=False,
            dropout_p=dropout_p
        )
    elif model_name == 'BaselineResNet34':
        model = BaselineResNet34(
            num_classes=num_classes,
            pretrained=False
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    # Load checkpoint
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    return model


def predict_single_image(
    image_path: str,
    model,
    mc_inference,
    config: dict,
    device: str,
    logger
) -> Dict:
    """
    Predict on a single image
    
    Returns:
        Dictionary with prediction, confidence, and uncertainty
    """
    # Load image
    image = np.load(image_path)  # Shape: (H, W) or (H, W, 3)
    
    # Apply validation transforms
    transform = get_val_transforms(config)
    
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    
    transformed = transform(image=image)
    image_tensor = transformed['image'].unsqueeze(0).to(device)  # (1, 3, H, W)
    
    # Get predictions with uncertainty
    mc_samples = config['evaluation'].get('mc_dropout_samples', 20)
    result = mc_inference.predict(image_tensor, num_samples=mc_samples)
    
    prediction = int(result['prediction'][0])
    confidence = float(result['confidence'][0])
    
    output = {
        'image': str(image_path),
        'prediction': 'tumor' if prediction == 1 else 'no_tumor',
        'confidence': round(confidence, 4),
        'mean_prob': round(float(result['mean_prob'][0]), 4)
    }
    
    # Add uncertainty quantiles if available
    if 'epistemic_uncertainty' in result:
        output['epistemic_uncertainty'] = round(float(result['epistemic_uncertainty'][0]), 4)
        output['aleatoric_uncertainty'] = round(float(result['aleatoric_uncertainty'][0]), 4)
        output.update({
            'uncertainty_q25': round(float(result['uncertainty_quantiles']['q25'][0]), 4),
            'uncertainty_q50': round(float(result['uncertainty_quantiles']['q50'][0]), 4),
            'uncertainty_q75': round(float(result['uncertainty_quantiles']['q75'][0]), 4)
        })
    
    logger.info(f"  {Path(image_path).name}: {output['prediction']} (confidence: {confidence:.4f})")
    
    return output


def predict_directory(
    input_dir: str,
    model,
    mc_inference,
    config: dict,
    device: str,
    logger
) -> List[Dict]:
    """Predict on all images in a directory"""
    input_path = Path(input_dir)
    image_files = list(input_path.glob('*.npy'))
    
    logger.info(f"\nProcessing {len(image_files)} images from {input_dir}")
    
    results = []
    for image_file in image_files:
        result = predict_single_image(
            str(image_file),
            model,
            mc_inference,
            config,
            device,
            logger
        )
        results.append(result)
    
    return results


def generate_cam_visualization(
    image_path: str,
    model,
    config: dict,
    device: str,
    output_dir: Path
):
    """Generate Grad-CAM++ visualization"""
    # Load image
    image = np.load(image_path)
    
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    
    # Apply transforms
    transform = get_val_transforms(config)
    transformed = transform(image=image)
    image_tensor = transformed['image'].unsqueeze(0).to(device)
    
    # Generate CAM
    target_layer_name = 'encoder.layer4'
    gradcam = GradCAMpp(model, target_layer_name)
    
    cam = gradcam.generate(image_tensor, target_class=1)
    
    # Save CAM
    output_path = output_dir / f"{Path(image_path).stem}_cam.npy"
    np.save(output_path, cam)
    
    return str(output_path)


def main(args):
    """Main inference function"""
    # Load configuration
    config = load_config(args.config)
    
    # Override device if provided
    if args.device:
        config['device'] = args.device
    
    device = config['device'] if torch.cuda.is_available() else 'cpu'
    
    # Setup logger
    logger = setup_logger(name='inference')
    
    logger.info("="*70)
    logger.info("Brain Tumor Classification - Inference")
    logger.info("="*70)
    logger.info(f"Model: {config['model']['name']}")
    logger.info(f"Checkpoint: {args.checkpoint}")
    logger.info(f"Device: {device}")
    
    # Load model
    logger.info("\nLoading model...")
    model = load_model(config, args.checkpoint, device)
    
    # Initialize MC Dropout inference
    mc_inference = MCDropoutInference(model, device)
    
    # Run inference
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single image
        result = predict_single_image(
            args.input,
            model,
            mc_inference,
            config,
            device,
            logger
        )
        results = [result]
        
    elif input_path.is_dir():
        # Directory of images
        results = predict_directory(
            args.input,
            model,
            mc_inference,
            config,
            device,
            logger
        )
    else:
        raise ValueError(f"Input path not found: {args.input}")
    
    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"\n✓ Results saved to: {output_path}")
    
    # Generate CAM visualizations if requested
    if args.generate_cam and input_path.is_file():
        logger.info("\nGenerating Grad-CAM++ visualization...")
        cam_dir = Path(args.output).parent / 'cam_visualizations' if args.output else Path('results/cam_visualizations')
        cam_dir.mkdir(parents=True, exist_ok=True)
        
        cam_path = generate_cam_visualization(
            args.input,
            model,
            config,
            device,
            cam_dir
        )
        logger.info(f"✓ CAM saved to: {cam_path}")
    
    logger.info("\nInference completed successfully! ✨")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run inference on brain tumor images')
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to configuration file'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to input image (.npy) or directory'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to save predictions (JSON)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (e.g., cuda:0, cpu)'
    )
    parser.add_argument(
        '--generate-cam',
        action='store_true',
        help='Generate Grad-CAM++ visualizations'
    )
    
    args = parser.parse_args()
    main(args)

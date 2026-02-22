"""
Configuration Management for Brain Tumor Classification

Centralized configuration loading and validation from YAML files.
Provides path resolution, default values, and hyperparameter access.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional


class Config:
    """
    Configuration container for experiment settings
    
    Loads configuration from YAML file and provides structured access
    to hyperparameters, paths, and model settings.
    
    Args:
        config_path: Path to YAML configuration file
        root_dir: Project root directory (defaults to parent of src/)
    """
    
    def __init__(self, config_path: str, root_dir: Optional[str] = None):
        self.config_path = Path(config_path)
        
        # Determine root directory
        if root_dir is None:
            # Assume src/config.py, so root is parent of src
            self.root_dir = Path(__file__).parent.parent
        else:
            self.root_dir = Path(root_dir)
        
        # Load configuration
        self.config = self._load_config()
        
        # Resolve paths
        self._resolve_paths()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load YAML configuration file"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        return config
    
    def _resolve_paths(self):
        """Resolve all paths relative to root directory"""
        # Data paths
        data_root = self.root_dir / self.config['data']['root_dir']
        self.config['data']['_resolved_root'] = str(data_root)
        
        # Checkpoint paths
        checkpoint_dir = self.root_dir / self.config['paths']['checkpoints_dir']
        self.config['paths']['_resolved_checkpoints'] = str(checkpoint_dir)
        
        # Logs paths
        logs_dir = self.root_dir / self.config['paths']['logs_dir']
        self.config['paths']['_resolved_logs'] = str(logs_dir)
        
        # Visualization paths
        vis_dir = self.root_dir / self.config['paths']['visualization_dir']
        self.config['paths']['_resolved_visualization'] = str(vis_dir)
    
    def get(self, key: str, default=None):
        """Get configuration value by key (supports nested keys with dots)"""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def __getitem__(self, key: str):
        """Dictionary-style access to config"""
        return self.config[key]
    
    def __contains__(self, key: str) -> bool:
        """Check if key exists in config"""
        return key in self.config
    
    # Convenience properties for common settings
    
    @property
    def experiment_name(self) -> str:
        return self.config['experiment_name']
    
    @property
    def seed(self) -> int:
        return self.config.get('seed', 42)
    
    @property
    def device(self) -> str:
        return self.config.get('device', 'cuda')
    
    @property
    def model_name(self) -> str:
        return self.config['model']['name']
    
    @property
    def data_root(self) -> str:
        return self.config['data']['_resolved_root']
    
    @property
    def checkpoint_dir(self) -> Path:
        return Path(self.config['paths']['_resolved_checkpoints'])
    
    @property
    def logs_dir(self) -> Path:
        return Path(self.config['paths']['_resolved_logs'])
    
    @property
    def batch_size(self) -> int:
        return self.config['training']['batch_size']
    
    @property
    def learning_rate(self) -> float:
        return self.config['training']['learning_rate']
    
    @property
    def epochs(self) -> int:
        return self.config['training']['epochs']
    
    @property
    def num_workers(self) -> int:
        return self.config['data'].get('num_workers', 0)
    
    def create_directories(self):
        """Create all necessary directories"""
        dirs_to_create = [
            self.checkpoint_dir,
            self.logs_dir,
            Path(self.config['paths']['_resolved_visualization'])
        ]
        
        for directory in dirs_to_create:
            directory.mkdir(parents=True, exist_ok=True)
    
    def save(self, output_path: str):
        """Save configuration to YAML file"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, indent=2)
    
    def __repr__(self) -> str:
        return f"Config(experiment='{self.experiment_name}', model='{self.model_name}')"


def load_config(config_path: str, root_dir: Optional[str] = None) -> Config:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to YAML configuration file
        root_dir: Project root directory (optional)
        
    Returns:
        Config object with loaded settings
    """
    return Config(config_path, root_dir)

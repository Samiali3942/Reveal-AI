"""Configuration loader utility."""
import yaml
import os
from pathlib import Path

def load_config(config_path="config/config.yaml"):
    """Load configuration from YAML file."""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    return config

def get_model_path(model_name, base_path="models/pretrained"):
    """Get path to pretrained model file."""
    return os.path.join(base_path, model_name)

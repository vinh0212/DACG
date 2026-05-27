#!/usr/bin/env python3
# src/utils/config.py

import os
import yaml
import json
import logging

logger = logging.getLogger(__name__)

def load_config(config_path):
    """
    Load configuration from a YAML or JSON file
    
    Args:
        config_path (str): Path to configuration file
        
    Returns:
        dict: Configuration dictionary
    """
    if not os.path.exists(config_path):
        logger.error(f"Configuration file not found: {config_path}")
        return {}
    
    try:
        ext = os.path.splitext(config_path)[1].lower()
        
        if ext == '.yaml' or ext == '.yml':
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
        elif ext == '.json':
            with open(config_path, 'r') as f:
                config = json.load(f)
        else:
            logger.warning(f"Unsupported configuration file format: {ext}")
            return {}
        
        logger.info(f"Loaded configuration from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Error loading configuration: {e}")
        return {}

def save_config(config, config_path):
    """
    Save configuration to a YAML or JSON file
    
    Args:
        config (dict): Configuration dictionary
        config_path (str): Path to save configuration file
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        
        ext = os.path.splitext(config_path)[1].lower()
        
        if ext == '.yaml' or ext == '.yml':
            with open(config_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False)
        elif ext == '.json':
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
        else:
            logger.warning(f"Unsupported configuration file format: {ext}")
            return False
        
        logger.info(f"Saved configuration to {config_path}")
        return True
    except Exception as e:
        logger.error(f"Error saving configuration: {e}")
        return False

def get_default_config():
    """
    Get default configuration
    
    Returns:
        dict: Default configuration dictionary
    """
    return {
        # Graph extraction settings
        'graph_extraction': {
            'timeout': 300,  # Timeout in seconds
            'max_file_size': 100,  # Max APK file size in MB
        },
        
        # Graph2Vec settings
        'graph2vec': {
            'dimensions': 128,
            'wl_iterations': 2,
            'epochs': 10,
            'min_count': 5,
            'down_sampling': 0.0001,
            'workers': 2,
            'learning_rate': 0.025
        },
        
        # Feature selection settings
        'feature_selection': {
            'method': 'model',  # 'none', 'variance', 'univariate', 'rfe', 'model', 'pca'
            'n_features': 64,
            'threshold': 0.01
        },
        
        # Classification settings
        'classification': {
            'model': 'random_forest',  # 'random_forest', 'svm', 'xgboost', 'gbm', 'knn', 'mlp'
            'test_size': 0.2,
            'random_state': 42,
            'tune_hyperparams': False
        },
        
        # Runtime settings
        'runtime': {
            'clean_temp': True,
            'log_level': 'INFO'
        }
    }
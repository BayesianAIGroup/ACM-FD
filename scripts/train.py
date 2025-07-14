#!/usr/bin/env python3
"""
Training script for diffusion models.
Simply specify a config file to train on your dataset.
"""

import argparse
import yaml
import sys

# Import from the package
from acm_fd import start, create_logger


def main():
    parser = argparse.ArgumentParser(description='Train diffusion models')
    parser.add_argument('config', type=str, help='Path to config file (e.g., configs/darcy_sample.yaml)')
    
    args = parser.parse_args()
    
    # Load configuration
    try:
        with open(args.config, 'r') as file:
            config = yaml.safe_load(file)
    except FileNotFoundError:
        print(f"Error: Config file '{args.config}' not found")
        print("Copy configs/darcy_sample.yaml and modify it for your dataset")
        return
    except Exception as e:
        print(f"Error loading config: {e}")
        return
    
    # Get dataset name for logging
    dataset_name = config.get('training', {}).get('dataset', 'unknown')
    
    # Create logger with timestamp-based folders
    logger = create_logger(config, dataset_name)
    
    # Log configuration summary
    logger.log_config_summary()
    
    # Start training
    try:
        start(config, logger)
    except Exception as e:
        logger.log_error(f"Training failed: {e}", e)
        sys.exit(1)


if __name__ == "__main__":
    main() 
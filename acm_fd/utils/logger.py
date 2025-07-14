import logging
import time
from pathlib import Path
from typing import Dict, Any


class TrainingLogger:
    """Logging utility for training with timestamp-based folders."""
    
    def __init__(self, config: Dict[str, Any], dataset_name: str):
        """
        Initialize logger with configuration.
        
        Args:
            config: Configuration dictionary
            dataset_name: Name of the dataset for folder naming
        """
        self.config = config
        self.dataset_name = dataset_name
        self.log_config = config.get('logging', {})
        
        # Create timestamp-based folder
        self.timestamp = int(time.time())
        self.folder_name = f"{self.timestamp}_{dataset_name}"
        
        # Setup paths
        self.setup_paths()
        
        # Setup logging
        self.setup_logging()
    
    def setup_paths(self):
        """Setup directory paths for logs and outputs."""
        base_dir = Path(self.config.get('training', {}).get('save_dir', 'results'))
        dataset_dir = base_dir / self.dataset_name
        timestamp_dir = dataset_dir / str(self.timestamp)
        self.log_dir = timestamp_dir / 'logs'
        self.checkpoint_dir = timestamp_dir / 'checkpoints'
        
        # Create directories
        dataset_dir.mkdir(parents=True, exist_ok=True)
        timestamp_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Dataset directory: {dataset_dir}")
        print(f"Timestamp directory: {timestamp_dir}")
        print(f"Log directory: {self.log_dir}")
        print(f"Checkpoint directory: {self.checkpoint_dir}")
    
    def setup_logging(self):
        """Setup simple logging configuration."""
        log_file = self.log_config.get('log_file', 'training.log')
        
        # Create logger
        self.logger = logging.getLogger('diffusion_training')
        
        # Get log level from config, default to INFO
        log_level_str = self.log_config.get('log_level', 'INFO').upper()
        log_level = getattr(logging, log_level_str, logging.INFO)
        self.logger.setLevel(log_level)
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Create formatter
        formatter = logging.Formatter('%(asctime)s - %(message)s')
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler
        log_file_path = self.log_dir / log_file
        file_handler = logging.FileHandler(log_file_path)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        
        # Log initial information
        self.logger.info(f"Training started for dataset: {self.dataset_name}")
        self.logger.info(f"Timestamp folder: {self.folder_name}")
        self.logger.info(f"Log directory: {self.log_dir}")
        self.logger.info(f"Checkpoint directory: {self.checkpoint_dir}")
    
    def log_config_summary(self):
        """Log a summary of the configuration."""
        self.logger.info("=" * 50)
        self.logger.info("CONFIGURATION SUMMARY")
        self.logger.info("=" * 50)
        
        # Training config
        train_config = self.config.get('training', {})
        self.logger.info(f"Dataset: {train_config.get('dataset', 'unknown')}")
        self.logger.info(f"Data path: {train_config.get('data_path', 'unknown')}")
        self.logger.info(f"Epochs: {train_config.get('epochs', 'unknown')}")
        self.logger.info(f"Batch size: {train_config.get('batchsize', 'unknown')}")
        self.logger.info(f"Learning rate: {train_config.get('optimizer', {}).get('lr', 'unknown')}")
        self.logger.info(f"Grid dimensions: {train_config.get('H', 'unknown')}x{train_config.get('W', 'unknown')}")
        
        # Model config
        model_config = train_config.get('model', {})
        self.logger.info(f"Model modes: {model_config.get('n_modes', 'unknown')}")
        self.logger.info(f"Model layers: {model_config.get('n_layers', 'unknown')}")
        self.logger.info(f"Hidden channels: {model_config.get('hidden_channels', 'unknown')}")
        
        # Logging config
        self.logger.info(f"Log to console: {self.log_config.get('log_to_console', True)}")
        self.logger.info(f"Log to file: {self.log_config.get('log_to_file', True)}")
        
        self.logger.info("=" * 50)
    
    def log_training_progress(self, epoch: int, loss: float, lr: float):
        """Log training progress."""
        self.logger.info(f"Epoch {epoch:5d} | Loss: {loss:.6f} | LR: {lr:.6f}")
    
    def log_evaluation_results(self, test_errors: list, val_errors: list):
        """Log evaluation results."""
        self.logger.info("=" * 50)
        self.logger.info("EVALUATION RESULTS")
        self.logger.info("=" * 50)
        
        for i, (test_err, val_err) in enumerate(zip(test_errors, val_errors)):
            self.logger.info(f"Task {i}:")
            for j, (te, ve) in enumerate(zip(test_err, val_err)):
                self.logger.info(f"  Source {j}: Test={te:.6f}, Val={ve:.6f}")
        
        self.logger.info("=" * 50)
    
    def log_checkpoint_saved(self, epoch: int, filepath: str):
        """Log when a checkpoint is saved."""
        self.logger.info(f"Checkpoint saved at epoch {epoch}: {filepath}")
    
    def log_error(self, error_msg: str):
        """Log errors."""
        self.logger.info(f"ERROR: {error_msg}")
    
    def log_warning(self, warning_msg: str):
        """Log warnings."""
        self.logger.info(f"WARNING: {warning_msg}")
    
    def get_logger(self):
        """Get the main logger."""
        return self.logger
    
    def get_checkpoint_dir(self):
        """Get the checkpoint directory."""
        return self.checkpoint_dir
    
    def get_log_dir(self):
        """Get the log directory."""
        return self.log_dir
    
    def get_folder_name(self):
        """Get the timestamp folder name."""
        return self.folder_name


def create_logger(config: Dict[str, Any], dataset_name: str) -> TrainingLogger:
    """Factory function to create a training logger."""
    return TrainingLogger(config, dataset_name) 
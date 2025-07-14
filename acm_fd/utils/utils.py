import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import pickle

class GridDataLoader(nn.Module):
    """
    Expects data to be in format: [train, test, val] where each is a list of numpy arrays
    Each array shape: (batch_size, num_points, 3) where 3 = [value, x_pos, y_pos]
    We extract only the value (index 0) and reshape to grid format
    """
    def __init__(self, data, batch_size_train, batch_size_test, batch_size_val, H=64, W=64, device="cuda"):
        super().__init__()
        self.H = H
        self.W = W
        self.device = device
        train, test, val = data
        
        # Data shape: train/test/val are lists of numpy arrays
        # Each array shape: (batch_size, num_points, 3) where 3 = [value, x_pos, y_pos]
        print(f"Original data shapes - train: {len(train)} sources, test: {len(test)} sources, val: {len(val)} sources")
        print(f"Grid dimensions - H: {H}, W: {W}")
        print(f"Using device: {device}")
        
        train_data = []
        test_data = []
        val_data = []
        
        for source_idx in range(len(train)):
            # Extract values and reshape to (batch_size, H, W)
            train_source = torch.tensor(train[source_idx], dtype=torch.float32)
            test_source = torch.tensor(test[source_idx], dtype=torch.float32)
            val_source = torch.tensor(val[source_idx], dtype=torch.float32)
            
            # Extract only the values (index 0) and reshape to grid
            train_values = train_source[:, :, 0].reshape(-1, H, W)  # (batch_size, H, W)
            test_values = test_source[:, :, 0].reshape(-1, H, W)    # (batch_size, H, W)
            val_values = val_source[:, :, 0].reshape(-1, H, W)      # (batch_size, H, W)
            
            train_data.append(train_values)
            test_data.append(test_values)
            val_data.append(val_values)
        
        # Stack along the last dimension to get (batch_size, H, W, num_sources)
        train_data = torch.stack(train_data, dim=-1).to(device)
        test_data = torch.stack(test_data, dim=-1).to(device)
        val_data = torch.stack(val_data, dim=-1).to(device)
        
        print(f"After extraction and reshaping - train_data shape: {train_data.shape}, test_data shape: {test_data.shape}, val_data shape: {val_data.shape}")
        
        # Normalize data
        # Calculate means and stds per variable (last dimension)
        self.means = [train_data[:,:,:,i].mean() for i in range(train_data.shape[-1])]
        self.std = [train_data[:,:,:,i].std() for i in range(train_data.shape[-1])]
        
        print(f"Normalization - means: {self.means}, stds: {self.std}")
        
        # Normalize all datasets per variable
        for i in range(train_data.shape[-1]):
            train_data[:,:,:,i] = (train_data[:,:,:,i] - self.means[i]) / self.std[i]
            test_data[:,:,:,i] = (test_data[:,:,:,i] - self.means[i]) / self.std[i]
            val_data[:,:,:,i] = (val_data[:,:,:,i] - self.means[i]) / self.std[i]
        
        print(f"After normalization - train_data shape: {train_data.shape}")
        
        # Create data loaders
        # DataLoader will return batches of shape: (batch_size, H, W, num_variables)
        self.train_loader = DataLoader(TensorDataset(train_data), batch_size=batch_size_train, shuffle=True)
        self.test_loader = DataLoader(TensorDataset(test_data), batch_size=batch_size_test, shuffle=False)
        self.val_loader = DataLoader(TensorDataset(val_data), batch_size=batch_size_val, shuffle=False)
        
        print(f"Data loaders created - train batches: {len(self.train_loader)}, test batches: {len(self.test_loader)}, val batches: {len(self.val_loader)}")
    
    def get_data_loader(self):
        return self.train_loader, self.test_loader, self.val_loader
    
    def get_preds_from_grid(self, source_idx, y, idx, data_type):
        """
        Calculate error for predictions.
        
        Args:
            source_idx: which source variable (0, 1, 2, etc.)
            y: predicted values (normalized) - shape: (H*W,) or (H, W)
            idx: batch index
            data_type: "test" or "val"
        
        Returns:
            error: relative error
        """
        # y shape: (H*W,) or (H, W) -> reshape to (H, W)
        if len(y.shape) == 1:
            y = y.reshape(self.H, self.W)
        
        # Denormalize: y_new = y * std + mean
        y_new = y * self.std[source_idx] + self.means[source_idx]
        
        # Get true values from the appropriate dataset
        if data_type == "test":
            true_data = self.test_loader.dataset.tensors[0][idx, :, :, source_idx]
        elif data_type == "val":
            true_data = self.val_loader.dataset.tensors[0][idx, :, :, source_idx]
        else:
            raise ValueError(f"Unknown data_type: {data_type}")
        
        # Denormalize true values
        true_new = true_data * self.std[source_idx] + self.means[source_idx]
        
        # Calculate relative error
        error = torch.sqrt(torch.sum((y_new - true_new)**2) / torch.sum(true_new**2))
        
        return error





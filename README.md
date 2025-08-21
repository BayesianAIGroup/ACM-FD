# Arbitrarily-Conditioned Multi-Functional Diffusion for Multi-Physics Emulation

This repository contains the official implementation of **# Arbitrarily-Conditioned Multi-Functional Diffusion for Multi-Physics Emulation**

## Quick Start

### 1. Installation

First, run the setup:

```bash
bash install.sh
```

### 2. Running Existing Datasets

The repository includes pre-configured setups for the datasets used in the paper:

#### Darcy Dataset
```bash
python scripts/train.py configs/darcy.yaml
```

#### Convection-Diffusion (CD) Dataset
```bash
python scripts/train.py configs/cd.yaml
```

### Training Your Own Dataset

#### 1. Copy and create your own config file
```bash
cp configs/darcy.yaml configs/my_dataset.yaml
```

#### 2. Train on your dataset
```bash
python scripts/train.py configs/my_dataset.yaml
```

## Configuration

### Sample Configuration
The `configs/darcy.yaml` contains a complete example configuration. Simply copy it and modify:

```yaml
training:
  # Dataset configuration - MODIFY THESE FOR YOUR DATASET
  dataset: "your_dataset_name"  # Change this to your dataset name
  data_path: "/path/to/your/data.pkl"  # Change this to your data file path
  
  # Model architecture
  model:
    n_modes: 18
    n_layers: 5
    hidden_channels: 256
    beta_1: 1.0e-4
    beta_T: 0.028
  
  # Training parameters
  epochs: 50000
  batchsize: 16
  grad_clip: 100.0
  
  # Grid dimensions
  H: 64
  W: 64
  
  # ... other parameters
```

## Configuration Parameters

### Training Parameters
- `dataset`: Dataset name
- `data_path`: Path to the dataset file
- `epochs`: Number of training epochs
- `batchsize`: Batch size
- `lr`: Learning rate
- `grad_clip`: Gradient clipping value

### Model Parameters
- `n_modes`: Number of Fourier modes
- `n_layers`: Number of layers
- `hidden_channels`: Hidden channel dimensions
- `beta_1`, `beta_T`: Diffusion parameters

### Grid Parameters
- `H`, `W`: Grid dimensions
- `use_gp`: Use Gaussian process for noises
- `ls`: Length scale for GP

### Masking Parameters
- `mask_prob`: Masking probability
- `use_channel_mask`: Enable channel masking
- `use_global_mask`: Enable global masking
- `condition_masks`: (Optional) Manually set up the conditioned functions

### Evaluation Parameters
- `prediction_tasks`: List of source indices to predict


## Data Format

The framework expects data in the following format:
- Pickle file containing a list of three arrays: `[train_data, test_data, val_data]`
- Each array contains numpy arrays of shape `(batch_size, num_points, 3)`
- The 3 dimensions are: `[value, x_pos, y_pos]`

### Dataset Paths

The current configurations expect datasets at these paths:
- **Darcy**: `/home/data/darcysmooth_grid_64.pkl`
- **Convection Diffusion**: `/home/data/convdiff256512_grid_64.pkl`

**Note**: You may need to update the `data_path` in the config files to point to your actual dataset locations.

### Downloading Datasets

You can download the datasets used in the paper from **[datasets](https://drive.google.com/drive/folders/1j-CVHLBBW4VgzdCAed_LFHcLzEF2V1ez?usp=sharing).**


## Logging and Outputs

### **Results Folder**
- Each dataset gets its own folder: `{dataset_name}/`
- Each training run creates a timestamp subfolder: `{timestamp}/`


### **Output Structure**
```
results/
└── {dataset_name}/
    └── {timestamp}/
        ├── logs/
        │   └── training.log
        └── checkpoints/
            ├── checkpoint_model.pt
            └── checkpoint_data_loader.pt

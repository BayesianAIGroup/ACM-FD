import os
import numpy as np
import torch
import torch.optim as optim
import pickle
from ..models.FunctionalDiffusion import (
    GaussianDiffusionSampler,
    GaussianDiffusionTrainer,
)
from ..models.Model import FNONet
from ..utils.utils import GridDataLoader


def start(config, logger=None):
    dataset = config["training"]["dataset"]
    save_path = config["training"]["save_dir"]    
    os.makedirs(save_path, exist_ok=True)    
    train_func(config, logger)


def test_func(test_loader, val_loader, sampler, data_loader, pred_list, n_samples, device, logger=None):
    test_error_list = []
    val_error_list = []    
    test_samples = len(test_loader.dataset)
    val_samples = len(val_loader.dataset)
    logger.logger.info(f"Test samples: {test_samples}, Val samples: {val_samples}")
    
    for item in pred_list:
        num_sources = len(item)
        test_error = torch.zeros(num_sources, dtype=torch.float32, device=device)
        
        with torch.no_grad():
            test_preds = []
            for i, (x,) in enumerate(test_loader):
                logger.logger.debug(f"Test batch {i} - x shape: {x.shape}")
                x_ddpm = x.detach().clone()
                ddpm_preds = sampler.sample(x_ddpm.permute(0,3,1,2), item)
                logger.logger.debug(f"Test batch {i} - ddpm_preds shape: {ddpm_preds.shape}")
                test_preds.append(ddpm_preds)
            test_preds = torch.cat(test_preds, axis=0)
            logger.logger.debug(f"Concatenated test_preds shape: {test_preds.shape}")
            for source_idx in range(num_sources):
                for pred_id in range(test_preds.shape[0]):
                    err = data_loader.get_preds_from_grid(item[source_idx], test_preds[pred_id, source_idx].reshape(-1), pred_id, "test")
                    test_error[source_idx] = test_error[source_idx] + err
            test_error = test_error / test_samples
            test_error_list.append(test_error)
        logger.logger.info(f"Test error list: {test_error_list}")
    
    for item in pred_list:
        num_sources = len(item)
        val_error = torch.zeros(num_sources, dtype=torch.float32, device=device)
        
        with torch.no_grad():
            val_preds = []
            for i, (x,) in enumerate(val_loader):
                logger.logger.debug(f"Val batch {i} - x shape: {x.shape}")
                x_ddpm = x.detach().clone()
                ddpm_preds = sampler.sample(x_ddpm.permute(0,3,1,2), item)
                logger.logger.debug(f"Val batch {i} - ddpm_preds shape: {ddpm_preds.shape}")
                val_preds.append(ddpm_preds)
            val_preds = torch.cat(val_preds, axis=0)
            logger.logger.debug(f"Concatenated val_preds shape: {val_preds.shape}")
            for source_idx in range(num_sources):
                for pred_id in range(val_preds.shape[0]):
                    err = data_loader.get_preds_from_grid(item[source_idx], val_preds[pred_id, source_idx].reshape(-1), pred_id, "val")
                    val_error[source_idx] = val_error[source_idx] + err
            val_error = val_error / val_samples
            val_error_list.append(val_error)
        logger.logger.info(f"Val error list: {val_error_list}")
    return test_error_list, val_error_list


def train_func(config, logger=None):
    train_config = config["training"]
    eval_config = config["evaluation"]
    dataset = train_config["dataset"]
    save_path = train_config["save_dir"]
    batchsize = train_config["batchsize"]
    data_path = train_config["data_path"]
    use_gp = train_config["use_gp"]
    ls = train_config["ls"]
    H = train_config["H"]
    W = train_config["W"]

    grad_clip = train_config["grad_clip"]
    modes = train_config["model"]["n_modes"]
    n_layers = train_config["model"]["n_layers"]
    hidden_channels = train_config["model"]["hidden_channels"]
    beta_1 = train_config["model"]["beta_1"]
    beta_T = train_config["model"]["beta_T"]
    condition_masks = None
    if "condition_masks" in train_config:
        condition_masks = train_config["condition_masks"]
        print(condition_masks)

    epochs = train_config["epochs"]
    lr = train_config["optimizer"]["lr"]
    eval_start_epoch = train_config.get("eval_start_epoch", 8000)  # Default to 8000 if not specified
    eval_interval = train_config.get("eval_interval", 1000)  # Default to 1000 if not specified

    prediction_tasks = eval_config["prediction_tasks"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.logger.info(f"Using device: {device}")

    # Get masking parameters from config
    mask_prob = train_config.get("mask_prob", 0.5)
    use_channel_mask = train_config.get("use_channel_mask", True)
    use_global_mask = train_config.get("use_global_mask", True)
    logger.logger.info(f"Masking - probability: {mask_prob}, channel: {use_channel_mask}, global: {use_global_mask}")

    with open(data_path, "rb") as file:
        data = pickle.load(file)
        logger.logger.info(f"Loaded data - train: {len(data[0])} sources, test: {len(data[1])} sources, val: {len(data[2])} sources")
        logger.logger.info(f"Grid dimensions from config - H: {H}, W: {W}")
        logger.logger.info(f"Prediction tasks from config: {prediction_tasks}")

    data_loader = GridDataLoader(data, batchsize, 100, 100, H=H, W=W, device=device)
    train_loader, test_loader, val_loader = data_loader.get_data_loader()
    
    sample_batch = next(iter(train_loader))[0]
    in_channels = sample_batch.shape[-1]  # Last dimension is number of variables
    logger.logger.info(f"Sample batch shape: {sample_batch.shape}, in_channels: {in_channels}")

    model = FNONet(in_channels, modes, n_layers, hidden_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    trainer = GaussianDiffusionTrainer(
        model,
        beta_1,
        beta_T,
        1000,
        use_gp=use_gp,
        ls=ls,
        num_sources=in_channels,
        H=H,
        W=W,
        device=device,
        mask_prob=mask_prob,
        use_channel_mask=use_channel_mask,
        use_global_mask=use_global_mask,
        condition_masks=condition_masks,
    ).to(device)
    
    sampler = GaussianDiffusionSampler(
        model,
        beta_1,
        beta_T,
        1000,
        use_gp=use_gp,
        ls=ls,
        num_sources=in_channels,
        H=H,
        W=W,
        device=device
    ).to(device)
    
    checkpoint_dir = logger.get_checkpoint_dir()
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for i, (x,) in enumerate(train_loader):
            optimizer.zero_grad()
            bs = x.shape[0]
            loss = trainer(x.permute(0,3,1,2)).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            train_loss += loss

        if (epoch + 0) % 5 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            logger.log_training_progress(epoch, train_loss.item(), current_lr)
            
        if (epoch + 0) % 5 == 0:
            model.eval()
            if epoch == 0:
                model_path = os.path.join(checkpoint_dir, "checkpoint_model.pt")
                data_loader_path = os.path.join(checkpoint_dir, "checkpoint_data_loader.pt")
                
                torch.save(
                    {"epoch": epoch, "model_state": model.state_dict()},
                    model_path,
                )
                torch.save(
                    {"epoch": epoch, "model_state": data_loader.state_dict()},
                    data_loader_path,
                )
                
                logger.log_checkpoint_saved(epoch, model_path)
                
                test_error_list, val_error_list = test_func(test_loader, val_loader, sampler, data_loader, prediction_tasks, 1, device, logger)
                logger.log_evaluation_results(test_error_list, val_error_list)
            elif (epoch + 0) % eval_interval == 0 and epoch >= eval_start_epoch:
                model_path = os.path.join(checkpoint_dir, "checkpoint_model.pt")
                data_loader_path = os.path.join(checkpoint_dir, "checkpoint_data_loader.pt")
                
                torch.save(
                    {"epoch": epoch, "model_state": model.state_dict()},
                    model_path,
                )
                torch.save(
                    {"epoch": epoch, "model_state": data_loader.state_dict()},
                    data_loader_path,
                )
                
                logger.log_checkpoint_saved(epoch, model_path)
                
                test_error_list, val_error_list = test_func(test_loader, val_loader, sampler, data_loader, prediction_tasks, 1, device, logger)
                logger.log_evaluation_results(test_error_list, val_error_list)
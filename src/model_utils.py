"""
Shared utilities for model initialization, loading, and inference.
Prevents code duplication across train_mlm.py and eval.py.
"""

import os
import torch
from . import (
    InputEmbedder,
    ExtraMsaStack,
    ExtraMsaEmbedder,
    EvoformerStack,
    MLMPredictionHead,
)


# Model architecture configuration
MODEL_CONFIG = {
    "c_m": 128,           # MSA embedding dimension
    "c_z": 32,            # Pair embedding dimension
    "c_e": 128,           # Extra MSA embedding dimension
    "f_e": 25,            # Extra MSA feature dimension
    "tf_dim": 21,         # Target feature dimension (20 AAs + gap)
    "num_blocks": 2,      # Number of Evoformer/ExtraMsaStack blocks
}


def build_model(config=None):
    """
    Build all model components with consistent configuration.
    
    Input: config (dict, optional) - override default MODEL_CONFIG
    Output: (embedder, extra_embedder, stack, evoformer, head)
    """
    if config is None:
        config = MODEL_CONFIG
    
    embedder = InputEmbedder(c_m=config["c_m"], c_z=config["c_z"], tf_dim=config["tf_dim"])
    extra_embedder = ExtraMsaEmbedder(f_e=config["f_e"], c_e=config["c_e"])
    stack = ExtraMsaStack(c_e=config["c_e"], c_z=config["c_z"], num_blocks=config["num_blocks"])
    evoformer = EvoformerStack(c_m=config["c_m"], c_z=config["c_z"], num_blocks=config["num_blocks"])
    head = MLMPredictionHead(c_m=config["c_m"])
    
    return embedder, extra_embedder, stack, evoformer, head


def set_model_device(models, device):
    """
    Move all models to device.
    
    Input: models (list or tuple of nn.Modules), device (torch.device or str)
    Output: None (modifies models in place)
    """
    for model in models:
        model.to(device)


def set_model_mode(models, mode="eval"):
    """
    Set all models to train or eval mode.
    
    Input: models (list or tuple of nn.Modules), mode (str: 'eval' or 'train')
    Output: None (modifies models in place)
    """
    for model in models:
        if mode == "eval":
            model.eval()
        elif mode == "train":
            model.train()
        else:
            raise ValueError(f"Invalid mode: {mode}. Use 'eval' or 'train'.")


def get_all_parameters(embedder, extra_embedder, stack, evoformer, head):
    """
    Aggregate all trainable parameters from all models.
    
    Input: embedder, extra_embedder, stack, evoformer, head (nn.Modules)
    Output: list of all parameters
    """
    return (
        list(embedder.parameters()) +
        list(extra_embedder.parameters()) +
        list(stack.parameters()) +
        list(evoformer.parameters()) +
        list(head.parameters())
    )


def run_forward_pass(batch, embedder, extra_embedder, stack, evoformer, head):
    """
    Run forward pass through the entire model pipeline.
    
    Input: batch (dict), embedder, extra_embedder, stack, evoformer, head (nn.Modules)
    Output: logits (N_seq, N_res, 23)
    """
    m_rep, z = embedder(batch)
    e = extra_embedder(batch)
    z = stack(e, z)
    m_rep, z = evoformer(m_rep, z)
    logits = head(m_rep)
    return logits


def batch_to_device(batch, device):
    """
    Move all tensors in batch dictionary to device.
    
    Input: batch (dict), device (torch.device or str)
    Output: batch (dict) with all tensors on device
    """
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def read_manifest(path):
    """
    Read manifest file (list of paths, one per line).
    
    Input: path (str) - path to manifest file
    Output: list of paths (stripped of whitespace)
    """
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def load_checkpoint(checkpoint_path, embedder, extra_embedder, stack, evoformer, head, device, 
                    load_optimizer_state=False, optimizer=None, scheduler=None):
    """
    Load model weights (and optionally optimizer state) from checkpoint.
    
    Input:
        checkpoint_path (str) - path to checkpoint file
        embedder, extra_embedder, stack, evoformer, head (nn.Modules) - model components
        device (torch.device) - device to load onto
        load_optimizer_state (bool) - whether to load optimizer/scheduler state
        optimizer (torch.optim.Optimizer, optional) - optimizer to load state into
        scheduler (torch.optim.lr_scheduler, optional) - scheduler to load state into
    
    Output: epoch (int) - epoch from checkpoint, or 0 if not found
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    embedder.load_state_dict(checkpoint["embedder"])
    extra_embedder.load_state_dict(checkpoint["extra_embedder"])
    stack.load_state_dict(checkpoint["stack"])
    evoformer.load_state_dict(checkpoint["evoformer"])
    head.load_state_dict(checkpoint["head"])
    
    if load_optimizer_state and optimizer is not None and scheduler is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
    
    return checkpoint.get("epoch", 0)


def save_checkpoint(checkpoint_path, embedder, extra_embedder, stack, evoformer, head, 
                   optimizer, scheduler, epoch):
    """
    Save model weights and optimizer state to checkpoint.
    
    Input:
        checkpoint_path (str) - path to save checkpoint
        embedder, extra_embedder, stack, evoformer, head (nn.Modules) - model components
        optimizer (torch.optim.Optimizer) - optimizer to save
        scheduler (torch.optim.lr_scheduler) - scheduler to save
        epoch (int) - current epoch number
    
    Output: None (saves to disk)
    """
    os.makedirs(os.path.dirname(checkpoint_path) or '.', exist_ok=True)
    torch.save({
        'epoch': epoch,
        'embedder': embedder.state_dict(),
        'extra_embedder': extra_embedder.state_dict(),
        'stack': stack.state_dict(),
        'evoformer': evoformer.state_dict(),
        'head': head.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
    }, checkpoint_path)

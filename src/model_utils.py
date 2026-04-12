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
)
from .structure_module import StructureModule
from .distogram_head import DistogramHead


# Model architecture configuration
MODEL_CONFIG = {
    "c_m": 128,           # MSA embedding dimension
    "c_z": 32,            # Pair embedding dimension
    "c_e": 128,           # Extra MSA embedding dimension
    "f_e": 25,            # Extra MSA feature dimension
    "tf_dim": 21,         # Target feature dimension (20 AAs + gap)
    "num_blocks": 2,      # Number of Evoformer/ExtraMsaStack blocks
}

MODEL_CONFIG_SMALL = {
    "c_m": 64,
    "c_z": 16,
    "c_e": 64,
    "f_e": 25,
    "tf_dim": 21,
    "num_blocks": 1,
}


def build_model(config=None):
    """
    Build all model components for structure prediction.
    
    Input: config (dict, optional) - override default MODEL_CONFIG
    Output: (embedder, extra_embedder, stack, evoformer, structure_module)
    """
    if config is None:
        config = MODEL_CONFIG
    
    embedder = InputEmbedder(c_m=config["c_m"], c_z=config["c_z"], tf_dim=config["tf_dim"])
    extra_embedder = ExtraMsaEmbedder(f_e=config["f_e"], c_e=config["c_e"])
    stack = ExtraMsaStack(c_e=config["c_e"], c_z=config["c_z"], num_blocks=config["num_blocks"])
    evoformer = EvoformerStack(c_m=config["c_m"], c_z=config["c_z"], num_blocks=config["num_blocks"])
    structure_module = StructureModule(c_s=config["c_m"], c_z=config["c_z"])
    return embedder, extra_embedder, stack, evoformer, structure_module


def build_distogram_head(config=None, num_distance_bins=64):
    """
    Build distogram (distance prediction) head as alternative to structure module.
    
    Input: config (dict, optional), num_distance_bins (int)
    Output: (embedder, extra_embedder, stack, evoformer, distogram_head)
    """
    if config is None:
        config = MODEL_CONFIG
    
    embedder = InputEmbedder(c_m=config["c_m"], c_z=config["c_z"], tf_dim=config["tf_dim"])
    extra_embedder = ExtraMsaEmbedder(f_e=config["f_e"], c_e=config["c_e"])
    stack = ExtraMsaStack(c_e=config["c_e"], c_z=config["c_z"], num_blocks=config["num_blocks"])
    evoformer = EvoformerStack(c_m=config["c_m"], c_z=config["c_z"], num_blocks=config["num_blocks"])
    distogram_head = DistogramHead(c_z=config["c_z"], num_distance_bins=num_distance_bins)
    return embedder, extra_embedder, stack, evoformer, distogram_head


def compute_pairwise_distances(backbone_coords: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise C-alpha distances from backbone coordinates.
    
    Input: backbone_coords (B, N_res, 4, 3) with [N, CA, C, O]
    Output: distances (B, N_res, N_res) pairwise CA-CA distances in Ångströms
    """
    # Extract CA atoms (index 1)
    ca_coords = backbone_coords[:, :, 1, :]  # (B, N_res, 3)
    
    # Compute pairwise distances
    diff = ca_coords.unsqueeze(2) - ca_coords.unsqueeze(1)  # (B, N_res, N_res, 3)
    distances = torch.linalg.norm(diff, dim=-1)  # (B, N_res, N_res)
    
    return distances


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


def run_forward_pass(batch, embedder, extra_embedder, stack, evoformer, structure_module):
    """
    Run forward pass through the structure prediction pipeline.
    
    Input: batch (dict), embedder, extra_embedder, stack, evoformer, structure_module (nn.Modules)
    Output: structure outputs dict
    """
    m_rep, z = embedder(batch)
    e = extra_embedder(batch)
    z = stack(e, z)
    m_rep, z = evoformer(m_rep, z)

    s = m_rep[:, 0, :, :]   # (B, N_res, c_m)

    # Unknown residues (X, index 20) have no defined rigid-body geometry, so we:
    #   1. Track which residues are unknown so we can exclude them from the loss
    #   2. Substitute ALA (index 0) as a dummy so the geometry code doesn't crash
    #      their coordinates will be wrong but they're masked out of the loss anyway.
    aatype_indices = batch["aatype"].argmax(dim=-1).long() 
    unknown_mask = aatype_indices >= 20                       # True where residue is X
    F = aatype_indices.clamp(max=19)                          
    # Store on batch so ca_loss can access it
    batch["unknown_mask"] = unknown_mask

    return structure_module(s, z, F)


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

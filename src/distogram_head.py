"""
Distogram training head for distance prediction.
Alternative to structure module: predicts pairwise distances instead of explicit coordinates.
"""

import torch
from torch import nn


class DistogramHead(nn.Module):
    """Predicts distance distribution between all residue pairs."""
    
    def __init__(self, c_z, num_distance_bins=64, max_distance=50.0):
        """Initialize distogram head.
        Input: c_z (int), num_distance_bins (int), max_distance (float)
        """
        super().__init__()
        self.num_distance_bins = num_distance_bins
        self.max_distance = max_distance
        
        self.linear = nn.Linear(c_z, num_distance_bins)
    
    def forward(self, pair_rep: torch.Tensor) -> dict:
        """Predict distance distribution.
        Input: pair_rep (B, N_res, N_res, c_z)
        Output: dict with logits, distances, distance_probs
        """
        # Project to distance bins
        logits = self.linear(pair_rep)  # (B, N_res, N_res, num_bins)

        probs = torch.softmax(logits, dim=-1)
        
        # Compute mean distance (expected value)
        bin_edges = torch.linspace(0, self.max_distance, self.num_distance_bins + 1, 
                                   device=pair_rep.device, dtype=pair_rep.dtype)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        
        distances = (probs * bin_centers).sum(dim=-1)  # (B, N_res, N_res)
        
        return {
            "logits": logits,
            "distances": distances,
            "distance_probs": probs,
        }
    
    def compute_loss(self, pred_logits: torch.Tensor, target_distances: torch.Tensor, 
                     mask: torch.Tensor = None) -> torch.Tensor:
        """Compute cross-entropy loss on distance bins.
        Input: pred_logits (B, N_res, N_res, num_bins), target_distances (B, N_res, N_res), mask
        Output: scalar loss
        """
        B, N_res = target_distances.shape[:2]
        device = target_distances.device
        
        # Put target distances into discrete bins
        bin_edges = torch.linspace(0, self.max_distance, self.num_distance_bins + 1,
                                   device=device, dtype=target_distances.dtype)
        
        #Find which bin each distance belongs to
        target_bins = torch.bucketize(target_distances, bin_edges) - 1
        target_bins = torch.clamp(target_bins, 0, self.num_distance_bins - 1)
        
        logits_flat = pred_logits.reshape(-1, self.num_distance_bins)
        targets_flat = target_bins.reshape(-1)
        
        if mask is not None:
            mask_flat = mask.reshape(-1)
            if mask_flat.sum() == 0:
                return logits_flat.sum() * 0.0
            logits_flat = logits_flat[mask_flat]
            targets_flat = targets_flat[mask_flat]
        
        loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)
        return loss

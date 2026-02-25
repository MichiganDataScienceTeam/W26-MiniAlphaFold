import torch
from torch import nn

class SharedDropout(nn.Module):
    """
    Coordinate dropout that shares a mask along one dimension.
    Useful for structured dropout across sequences or residues.
    """
    def __init__(self, shared_dim: int, p: float):
        super().__init__()
        self.dropout = nn.Dropout(p)
        self.shared_dim = shared_dim

    def forward(self, x: torch.tensor):
        """Apply structured dropout with broadcasting.
        Input: x (*, shared_dim, *) arbitrary shape
        Output: tensor (*, shared_dim, *) with dropout applied
        """
        # Create mask with target dimension size 1
        mask = self._create_dropout_mask(x)
        mask = self.dropout(mask)
        return x * mask
    
    def _create_dropout_mask(self, x: torch.tensor):
        """Generate dropout mask with shared dimension.
        Input: x (*, shared_dim, *) tensor to shape mask after
        Output: mask (*, 1, *) with shared_dim collapsed to 1
        """
        mask_shape = list(x.shape)
        mask_shape[self.shared_dim] = 1
        return torch.ones(mask_shape, device=x.device)

class DropoutRowwise(SharedDropout):
    """Dropout applied uniformly across sequence indices."""
    def __init__(self, p: float):
        super().__init__(shared_dim=-2, p=p)

class DropoutColumnwise(SharedDropout):
    """Dropout applied uniformly across position indices."""
    def __init__(self, p: float):
        super().__init__(shared_dim=-3, p=p)
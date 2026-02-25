import torch
from torch import nn
from .attention import MultiHeadAttention

class MSARowAttentionWithPairBias(nn.Module):
    """Cross-sequence attention with pair-based bias weights."""
    def __init__(self, c_m, c_z, c=32, N_head=8):
        """Initialize row attention.
        Input: c_m (MSA embedding dim), c_z (pair embedding dim), c (head dim, default 32), N_head (num heads, default 8)
        Output: Row attention module with pair bias
        """
        super().__init__()
        self.layer_norm_m = nn.LayerNorm(c_m)
        self.layer_norm_z = nn.LayerNorm(c_z)
        self.linear_z = nn.Linear(c_z, N_head, bias=False)
        self.mha = MultiHeadAttention(c_m, c, N_head, attn_dim=-2, gated=True)

    def forward(self, msa_rep, pair_rep):
        """Apply row-attention with pair bias.
        Input: msa_rep (N_seq, N_res, c_m), pair_rep (N_res, N_res, c_z)
        Output: (N_seq, N_res, c_m)
        """
        msa_normalized = self.layer_norm_m(msa_rep)
        pair_normalized = self.layer_norm_z(pair_rep)
        
        pair_bias = self.linear_z(pair_normalized)
        
        # Reshape for multi-head attention (heads must be at -3)
        pair_bias = pair_bias.moveaxis(-1, -3)
        
        return self.mha(msa_normalized, bias=pair_bias)

class MSAColumnAttention(nn.Module):
    """Within-sequence attention across the alignment."""
    def __init__(self, c_m, c=32, N_head=8):
        """Initialize column attention.
        Input: c_m (MSA embedding dim), c (head dim, default 32), N_head (num heads, default 8)
        Output: Column attention module
        """
        super().__init__()
        self.layer_norm_m = nn.LayerNorm(c_m)
        self.mha = MultiHeadAttention(c_m, c, N_head, attn_dim=-3, gated=True)

    def forward(self, msa_rep):
        """Apply column-attention to MSA.
        Input: msa_rep (N_seq, N_res, c_m)
        Output: (N_seq, N_res, c_m)
        """
        normalized_msa = self.layer_norm_m(msa_rep)

        return self.mha(normalized_msa)


class MSATransition(nn.Module):
    """
    Feed-forward transition layer for MSA representations.
    Applies layered non-linear transformations to refine features.
    """
    def __init__(self, c_m, n=4):
        """Initialize feed-forward layer.
        Input: c_m (MSA embedding dim), n (expansion factor, default 4)
        Output: MSA transition module
        """
        super().__init__()
        self.layer_norm = nn.LayerNorm(c_m)
        self.linear_1 = nn.Linear(c_m, n*c_m)
        self.relu = nn.ReLU()
        self.linear_2 = nn.Linear(n*c_m, c_m)

    def forward(self, msa_rep):
        """Apply feed-forward transformation.
        Input: msa_rep (N_seq, N_res, c_m)
        Output: (N_seq, N_res, c_m)
        """
        normalized = self.layer_norm(msa_rep)
        
        intermediate = self.linear_1(normalized)
        activated = self.relu(intermediate)
        output = self.linear_2(activated)
        
        return output

class OuterProductMean(nn.Module):
    """
    Computes rank-2 update to pairwise representations from MSA consensus.
    Integrates sequence covariance information into pairwise features.
    """
    def __init__(self, c_m, c_z, c=32):
        """Initialize outer product mean.
        Input: c_m (MSA embedding dim), c_z (pair embedding dim), c (factor embedding dim, default 32)
        Output: Rank-2 pairwise update module
        """
        super().__init__()
        self.layer_norm = nn.LayerNorm(c_m)
        self.linear_1 = nn.Linear(c_m, c)
        self.linear_2 = nn.Linear(c_m, c)
        self.linear_out = nn.Linear(c*c, c_z)

    def forward(self, msa_rep):
        """Compute rank-2 pairwise update from MSA.
        Input: msa_rep (N_seq, N_res, c_m)
        Output: (N_res, N_res, c_z)
        """
        num_sequences = msa_rep.shape[-3]
        
        normalized_msa = self.layer_norm(msa_rep)
        
        left_factor = self.linear_1(normalized_msa)
        right_factor = self.linear_2(normalized_msa)
        
        pairwise_outer = torch.einsum('...sic,...sjd->...ijcd', left_factor, right_factor)
        
        flattened = torch.flatten(pairwise_outer, start_dim=-2)
        scaled_output = self.linear_out(flattened) / num_sequences
        
        return scaled_output
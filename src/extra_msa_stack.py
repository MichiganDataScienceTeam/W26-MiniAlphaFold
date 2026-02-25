from torch import nn
from .attention import MultiHeadAttention
from .dropout import DropoutRowwise
from .msa_stack import MSARowAttentionWithPairBias, MSATransition, OuterProductMean
from .pair_stack import PairStack

class ExtraMsaEmbedder(nn.Module):
    """Project extra MSA features into embedding space."""
    
    def __init__(self, f_e, c_e):
        """Initialize embedder.
        Input: f_e (input feature dim), c_e (output embedding dim)
        Output: Linear projection layer
        """
        super().__init__()
        self.linear = nn.Linear(f_e, c_e)


    def forward(self, batch):
        """Project extra MSA features.
        Input: batch dict with 'extra_msa_feat' (N_extra, N_res, f_e)
        Output: embedded extra MSA (N_extra, N_res, c_e)
        """
        return self.linear(batch['extra_msa_feat'])

class MSAColumnGlobalAttention(nn.Module):
    """Global position-wise attention for deeply contextualized MSA features."""
    
    def __init__(self, c_m, c_z, c=8, N_head=8):
        """Initialize global attention.
        Input: c_m (MSA embedding dim), c_z (pair embedding dim), c (head dim, default 8), N_head (num heads, default 8)
        Output: Global attention module
        """

        super().__init__()
        self.layer_norm_m = nn.LayerNorm(c_m)
        self.global_attention = MultiHeadAttention(c_m, c, attn_dim=-3, N_head=N_head, gated=True, is_global=True)

    def forward(self, msa_rep):
        """Apply global position-wise attention.
        Input: msa_rep (N_seq, N_res, c_m)
        Output: (N_seq, N_res, c_m)
        """
        # Pre-activation normalization
        normalized_msa = self.layer_norm_m(msa_rep)
        # Apply global attention across positions
        return self.global_attention(normalized_msa)


class ExtraMsaBlock(nn.Module):
    """Refine extra MSA with row/column attention and pairwise updates."""
    
    def __init__(self, c_e, c_z):
        """Initialize extra MSA block.
        Input: c_e (extra MSA embedding dim), c_z (pair embedding dim)
        Output: Block for refining extra MSA
        """
        super().__init__()
        self.dropout_rowwise = DropoutRowwise(p=0.15)
        self.msa_att_row = MSARowAttentionWithPairBias(c_e, c_z, c=8)
        self.msa_att_col = MSAColumnGlobalAttention(c_e, c_z)
        self.msa_transition = MSATransition(c_e)
        self.outer_product_mean = OuterProductMean(c_e, c_z)
        self.core = PairStack(c_z)

    def forward(self, e, z):
        """Refine extra MSA and pair representations.
        Input: e (N_extra, N_res, c_e), z (N_res, N_res, c_z)
        Output: refined (e (N_extra, N_res, c_e), z (N_res, N_res, c_z))
        """
        # Skip processing if no extra MSA sequences (prevents inf/nan in outer_product_mean)
        if e.shape[0] == 0:
            return e, z

        # Refine MSA representation with attention and transitions
        e = self._update_msa_representation(e, z)
        
        # Update pairwise representation from MSA and pair stack refinement
        z = self._update_pair_representation(e, z)
        
        return e, z
    
    def _update_msa_representation(self, e, z):
        """Apply attention and transition layers to MSA.
        Input: e (N_extra, N_res, c_e), z (N_res, N_res, c_z) for bias
        Output: (N_extra, N_res, c_e)
        """
        e = e + self.dropout_rowwise(self.msa_att_row(e, z))
        e = e + self.msa_att_col(e)
        e = e + self.msa_transition(e)
        return e
    
    def _update_pair_representation(self, e, z):
        """Update pair representation from MSA and apply refinement.
        Input: e (N_extra, N_res, c_e) updated MSA, z (N_res, N_res, c_z) pair rep
        Output: (N_res, N_res, c_z) updated pair rep
        """
        z = z + self.outer_product_mean(e)
        z = self.core(z)
        return z
        


class ExtraMsaStack(nn.Module):
    """
    Multi-layer processor for secondary sequence alignments.
    Refines pairwise and MSA representations using auxiliary sequence data.
    """
    
    def __init__(self, c_e, c_z, num_blocks):
        """Initialize extra MSA stack.
        Input: c_e (extra MSA embedding dim), c_z (pair embedding dim), num_blocks (number of blocks)
        Output: Stack of extra MSA processing blocks
        """
        super().__init__()
        self.blocks = nn.ModuleList(
            [ExtraMsaBlock(c_e, c_z) for _ in range(num_blocks)]
        )

    def forward(self, extra_msa_rep, pair_rep):
        """Iteratively process all auxiliary sequences.
        Input: extra_msa_rep (N_extra, N_res, c_e), pair_rep (N_res, N_res, c_z)
        Output: pair_rep (N_res, N_res, c_z) updated
        """
        for block in self.blocks:
            extra_msa_rep, pair_rep = block(extra_msa_rep, pair_rep)
        return pair_rep
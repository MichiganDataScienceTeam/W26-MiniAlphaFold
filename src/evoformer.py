import torch
from torch import nn
from .msa_stack import (
    MSARowAttentionWithPairBias,
    MSAColumnAttention,
    MSATransition,
    OuterProductMean,
)
from .pair_stack import PairStack
from .dropout import DropoutRowwise


class EvoformerBlock(nn.Module):
    """Refined MSA and pairwise features through parallel attention operations."""

    def __init__(self, c_m, c_z):
        """Initialize evoformer block.
        Input: c_m (MSA embedding dim), c_z (pair embedding dim)
        Output: Block for refining both MSA and pairwise representations
        """
        super().__init__()
        self.dropout_rowwise = DropoutRowwise(p=0.15)
        self.msa_att_row = MSARowAttentionWithPairBias(c_m, c_z, c=8)
        self.msa_att_col = MSAColumnAttention(c_m)
        self.msa_transition = MSATransition(c_m)
        self.outer_product_mean = OuterProductMean(c_m, c_z)
        self.core = PairStack(c_z)

    def forward(self, msa_rep, pair_rep):
        """Apply one iteration of refinement.
        Input: msa_rep (N_seq, N_res, c_m), pair_rep (N_res, N_res, c_z)
        Output: (N_seq, N_res, c_m), (N_res, N_res, c_z)
        """
        msa_rep = self._process_msa_features(msa_rep, pair_rep)
        
        pair_rep = self._update_pairwise_features(msa_rep, pair_rep)
        
        return msa_rep, pair_rep
    
    def _process_msa_features(self, msa_rep, pair_rep):
        """Apply row/column attention and transitions to MSA."""
        msa_rep = msa_rep + self.dropout_rowwise(self.msa_att_row(msa_rep, pair_rep))
        msa_rep = msa_rep + self.msa_att_col(msa_rep)
        msa_rep = msa_rep + self.msa_transition(msa_rep)
        return msa_rep
    
    def _update_pairwise_features(self, msa_rep, pair_rep):
        """Update pair features from MSA consensus and pair stack."""
        pair_rep = pair_rep + self.outer_product_mean(msa_rep)
        pair_rep = self.core(pair_rep)
        return pair_rep


class EvoformerStack(nn.Module):
    """
    Main sequence-structure refinement pipeline.
    Stacks multiple Evoformer blocks to iteratively improve
    both sequence and structural representations.
    """

    def __init__(self, c_m, c_z, num_blocks):
        """Initialize evoformer stack.
        Input: c_m (MSA embedding dim), c_z (pair embedding dim), num_blocks (number of blocks)
        Output: Stack of evoformer blocks
        """
        super().__init__()
        self.blocks = nn.ModuleList(
            [EvoformerBlock(c_m, c_z) for _ in range(num_blocks)]
        )

    def forward(self, msa_rep, pair_rep):
        """Iteratively refine MSA and pair representations through all blocks.
        Input: msa_rep (N_seq, N_res, c_m), pair_rep (N_res, N_res, c_z)
        Output: msa_rep (N_seq, N_res, c_m), pair_rep (N_res, N_res, c_z)
        """
        for block in self.blocks:
            msa_rep, pair_rep = block(msa_rep, pair_rep)
        return msa_rep, pair_rep

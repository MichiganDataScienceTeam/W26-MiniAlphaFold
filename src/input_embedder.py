import torch
from torch import nn

class InputEmbedder(nn.Module):
    """Embed MSA and target features into sequence and pairwise representations."""

    def __init__(self, c_m, c_z, tf_dim, msa_feat_dim=49, vbins=32):
        """Initialize embedder.
        Input: c_m (MSA embedding dim), c_z (pair embedding dim), tf_dim (target feature dim), msa_feat_dim (MSA feature dim, default 49), vbins (position bins, default 32)
        Output: Embedder module with linear projections
        """
        super().__init__()
        self.tf_dim = tf_dim
        self.vbins = vbins
        self.linear_tf_z_i = nn.Linear(tf_dim, c_z)
        self.linear_tf_z_j = nn.Linear(tf_dim, c_z)
        self.linear_tf_m = nn.Linear(tf_dim, c_m)
        self.linear_msa_m = nn.Linear(msa_feat_dim, c_m)
        self.linear_relpos = nn.Linear(2*vbins+1, c_z)

    def relpos(self, residue_index):
        """Compute relative position encoding from residue indices.
        Input: residue_index (N_res,)
        Output: position embeddings (N_res, N_res, c_z)
        """
        residue_index = residue_index.long()
        d = residue_index.unsqueeze(-1) - residue_index.unsqueeze(-2)
        d_clipped = torch.clamp(d, -self.vbins, self.vbins) + self.vbins
        d_onehot = nn.functional.one_hot(d_clipped, num_classes=2*self.vbins+1).to(dtype=self.linear_relpos.weight.dtype)
        return self.linear_relpos(d_onehot)
        

    def forward(self, batch):
        """Embed MSA and target features.
        Input: batch dict with 'msa_feat' (N_seq, N_res, 49), 'target_feat' (N_res, 21), 'residue_index' (N_res,)
        Output: msa_rep (N_seq, N_res, c_m), pair_rep (N_res, N_res, c_z)
        """
        msa_feat = batch['msa_feat']
        target_feat = batch['target_feat']
        residue_index = batch['residue_index']

        pair_rep = self._initialize_pairwise(target_feat, residue_index)
        msa_rep = self._initialize_msa(msa_feat, target_feat)
        
        return msa_rep, pair_rep
    
    def _initialize_pairwise(self, target_feat, residue_index):
        """Construct pairwise representation from target features and positions.
        Input: target_feat (N_res, 21), residue_index (N_res,)
        Output: pair_rep (N_res, N_res, c_z)
        """
        left_emb = self.linear_tf_z_i(target_feat)
        right_emb = self.linear_tf_z_j(target_feat)
        
        # Outer sum of projections
        pair_rep = left_emb.unsqueeze(-2) + right_emb.unsqueeze(-3)
        
        pair_rep = pair_rep + self.relpos(residue_index)
        
        return pair_rep
    
    def _initialize_msa(self, msa_feat, target_feat):
        """Construct MSA representation from sequence and target features.
        Input: msa_feat (N_seq, N_res, 49), target_feat (N_res, 21)
        Output: msa_rep (N_seq, N_res, c_m)
        """
        msa_from_alignment = self.linear_msa_m(msa_feat)
        
        # Broadcast target features across sequences
        target_feat_expanded = target_feat.unsqueeze(-3)
        msa_from_target = self.linear_tf_m(target_feat_expanded)
        
        msa_rep = msa_from_alignment + msa_from_target
        
        return msa_rep

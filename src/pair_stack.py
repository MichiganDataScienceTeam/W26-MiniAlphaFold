import torch
from torch import nn
from .dropout import DropoutRowwise, DropoutColumnwise
from .attention import MultiHeadAttention

class TriangleMultiplication(nn.Module):
    """Update pair features via low-rank multiplicative factorization."""

    def __init__(self, c_z, mult_type, c=128):
        """Initialize triangle multiplication.
        Input: c_z (pair embedding dim), mult_type (factorization type 'outgoing'/'incoming'), c (hidden dim, default 128)
        Output: Triangle multiplication module
        """
        super().__init__()
        if mult_type not in {'outgoing', 'incoming'}:
            raise ValueError(f'mult_type must be either "outgoing" or "incoming" but is {mult_type}.')

        self.mult_type = mult_type
        self.layer_norm_in = nn.LayerNorm(c_z)
        self.layer_norm_out = nn.LayerNorm(c)
        self.linear_a_p = nn.Linear(c_z, c)
        self.linear_a_g = nn.Linear(c_z, c)
        self.linear_b_p = nn.Linear(c_z, c)
        self.linear_b_g = nn.Linear(c_z, c)
        self.linear_g = nn.Linear(c_z, c_z)
        self.linear_z = nn.Linear(c, c_z)

    def forward(self, pair_rep):
        """Apply multiplicative factorization.
        Input: pair_rep (N_res, N_res, c_z)
        Output: (N_res, N_res, c_z)
        """

        normalized = self.layer_norm_in(pair_rep)
        gate = torch.sigmoid(self.linear_g(normalized))
        
        # Compute left and right factors with gating
        left_gate = torch.sigmoid(self.linear_a_g(normalized))
        left_feat = left_gate * self.linear_a_p(normalized)
        
        right_gate = torch.sigmoid(self.linear_b_g(normalized))
        right_feat = right_gate * self.linear_b_p(normalized)
        
        if self.mult_type == 'outgoing':
            product = torch.einsum('...ikc,...jkc->...ijc', left_feat, right_feat)
        else:
            product = torch.einsum('...kic,...kjc->...ijc', left_feat, right_feat)
        
        projected = self.linear_z(self.layer_norm_out(product))
        return gate * projected

class TriangleAttention(nn.Module):
    """Attend over residue pairs along graph edges in pairwise space."""
    def __init__(self, c_z, node_type, c=32, N_head=4):
        """Initialize triangle attention.
        Input: c_z (pair embedding dim), node_type (attention type 'starting_node'/'ending_node'), c (head dim, default 32), N_head (num heads, default 4)
        Output: Triangle attention module
        """
        super().__init__()
        if node_type not in {'starting_node', 'ending_node'}:
            raise ValueError(f'node_type must be either "starting_node" or "ending_node" but is {node_type}')

        self.node_type = node_type
        self.layer_norm = nn.LayerNorm(c_z)
        attn_dim = -2 if node_type == 'starting_node' else -3
        self.mha = MultiHeadAttention(c_z, c, N_head, attn_dim, gated=True)
        self.linear = nn.Linear(c_z, N_head, bias=False)

    def forward(self, pair_rep):
        """Apply attention refinement.
        Input: pair_rep (N_res, N_res, c_z)
        Output: (N_res, N_res, c_z)
        """
        query = self.layer_norm(pair_rep)
        raw_bias = self.linear(query)
        
        # Reshape bias for attention mechanism
        attn_bias = raw_bias.moveaxis(-1, -3)
        
        if self.node_type == 'ending_node':
            attn_bias = attn_bias.transpose(-1, -2)
        
        return self.mha(query, bias=attn_bias)

class PairTransition(nn.Module):
    """Feed-forward layer with hidden expansion for pairwise features."""
    
    def __init__(self, c_z, n=4):
        """Initialize transition.
        Input: c_z (pair embedding dim), n (expansion factor, default 4)
        Output: Feed-forward transition layer
        """
        super().__init__()
        self.layer_norm = nn.LayerNorm(c_z)
        self.linear_1 = nn.Linear(c_z, n*c_z)
        self.relu = nn.ReLU()
        self.linear_2 = nn.Linear(n*c_z, c_z)

    def forward(self, pair_rep):
        """Apply feed-forward transformation.
        Input: pair_rep (N_res, N_res, c_z)
        Output: (N_res, N_res, c_z)
        """
        pair_rep = self.layer_norm(pair_rep)
        hidden = self.linear_1(pair_rep)
        return self.linear_2(self.relu(hidden))


class PairStack(nn.Module):
    """Refine pairwise features through multiplication, attention, and transitions."""

    def __init__(self, c_z):
        """Initialize pair stack.
        Input: c_z (pair embedding dimension)
        Output: Stack of pair update operations
        """
        super().__init__()
        self.dropout_rowwise = DropoutRowwise(p=0.25)
        self.dropout_columnwise = DropoutColumnwise(p=0.25)
        self.tri_mul_out = TriangleMultiplication(c_z, mult_type='outgoing')
        self.tri_mul_in = TriangleMultiplication(c_z, mult_type='incoming')
        self.tri_att_start = TriangleAttention(c_z, node_type='starting_node')
        self.tri_att_end = TriangleAttention(c_z, node_type='ending_node')
        self.pair_transition = PairTransition(c_z)

    def forward(self, pair_rep):
        """Sequentially apply all update mechanisms.
        Input: pair_rep (N_res, N_res, c_z)
        Output: (N_res, N_res, c_z)
        """
        pair_rep = self._apply_multiplicative_updates(pair_rep)
        
        pair_rep = self._apply_attention_updates(pair_rep)
        
        pair_rep = pair_rep + self.pair_transition(pair_rep)
        
        return pair_rep
    
    def _apply_multiplicative_updates(self, pair_rep):
        """Apply outgoing and incoming multiplicative updates."""
        pair_rep = pair_rep + self.dropout_rowwise(self.tri_mul_out(pair_rep))
        pair_rep = pair_rep + self.dropout_rowwise(self.tri_mul_in(pair_rep))
        return pair_rep
    
    def _apply_attention_updates(self, pair_rep):
        """Apply triangle attention from both directions."""
        pair_rep = pair_rep + self.dropout_rowwise(self.tri_att_start(pair_rep))
        pair_rep = pair_rep + self.dropout_columnwise(self.tri_att_end(pair_rep))
        return pair_rep
        
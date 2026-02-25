import torch
import math
from torch import nn

class MultiHeadAttention(nn.Module):
    """Multi-head attention module with optional gating and global modes."""

    def __init__(self, c_in, c, N_head, attn_dim, gated=False, is_global=False, use_bias_for_embeddings=False):
        """Initialize multi-head attention.
        Input: c_in (input channels), c (per-head dim), N_head (num heads), attn_dim (attention axis), gated (apply gating), is_global (compress q), use_bias_for_embeddings (qkv bias)
        Output: Multi-head attention module
        """
        super().__init__()

        self.c_in = c_in
        self.c = c
        self.N_head = N_head
        self.gated = gated
        self.attn_dim = attn_dim
        self.is_global = is_global
        
        self.linear_q = nn.Linear(c_in, c*N_head, bias=use_bias_for_embeddings)

        c_kv = c if is_global else c*N_head
        self.linear_k = nn.Linear(c_in, c_kv, bias=use_bias_for_embeddings)
        self.linear_v = nn.Linear(c_in, c_kv, bias=use_bias_for_embeddings)

        self.linear_o = nn.Linear(c*N_head, c_in)

        if gated:
            self.linear_g = nn.Linear(c_in, c*N_head)

        self.last_attn_weights = None  # stored during forward for visualization

    def prepare_qkv(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """Rearrange Q/K/V embeddings for multi-head attention.
        Input: q, k, v (*, q/k/v, *, N_head*c)
        Output: q, k, v (*, N_head, q/k/v, c)
        """

        q = q.movedim(self.attn_dim, -2)
        k = k.movedim(self.attn_dim, -2)
        v = v.movedim(self.attn_dim, -2)

        q_shape = q.shape[:-1] + (self.N_head, self.c)
        k_shape = k.shape[:-1] + (self.N_head, self.c)
        v_shape = v.shape[:-1] + (self.N_head, self.c)

        q = q.view(q_shape)
        k = k.view(k_shape)
        v = v.view(v_shape)

        q = q.transpose(-2, -3)
        k = k.transpose(-2, -3)
        v = v.transpose(-2, -3)

        return q, k, v

    def prepare_qkv_global(self, q, k, v):
        """Reshape embeddings for global attention.
        Input: q, k, v (*, seq, *, N_head*c)
        Output: q (*, N_head, 1, c), k, v (*, 1, seq, c)
        """

        q = q.movedim(self.attn_dim, -2)
        k = k.movedim(self.attn_dim, -2)
        v = v.movedim(self.attn_dim, -2)

        q_shape = q.shape[:-1] + (self.N_head, self.c)
        q = q.view(q_shape)

        q = q.transpose(-2, -3)
        k = k.unsqueeze(-3)
        v = v.unsqueeze(-3)

        q = torch.mean(q, dim=-2, keepdim=True)

        return q, k, v

    def forward(self, x, bias=None, attention_mask=None):
        """Compute attention-based output.
        Input: x (*, seq, *, c_in), bias optional (*, N_head, seq, seq), attention_mask optional (*, seq)
        Output: (*, seq, *, c_in)
        """
        q, k, v = self._compute_qkv(x)
        attention_scores = self._compute_attention_scores(q, k, bias, attention_mask)
        output = self._compute_weighted_values(attention_scores, v)
        output = self._rearrange_output(output, x)
        output = self._apply_gating_and_output(output, x)
        
        return output
    
    def _compute_qkv(self, x):
        """Compute and rearrange Q/K/V embeddings.
        Input: x (*, seq, *, c_in)
        Output: (q, k, v) each (*, N_head, seq, c)
        """
        q = self.linear_q(x)
        k = self.linear_k(x)
        v = self.linear_v(x)

        if self.is_global:
            q, k, v = self.prepare_qkv_global(q, k, v)
        else:
            q, k, v = self.prepare_qkv(q, k, v)

        q = q / math.sqrt(self.c)
        
        return q, k, v
    
    def _compute_attention_scores(self, q, k, bias=None, attention_mask=None):
        """Compute and normalize attention scores.
        Input: q (*, N_head, q, c), k (*, N_head, k, c), bias optional, attention_mask optional
        Output: softmax attention weights (*, N_head, q, k)
        """
        # Compute raw attention scores
        scores = torch.einsum('...qc,...kc->...qk', q, k)
        
        # Apply bias if provided
        if bias is not None:
            bias_batch_shape = bias.shape[:-3]
            bias_bc_shape = bias_batch_shape + (1,) * (scores.ndim - len(bias_batch_shape) - 3) + bias.shape[-3:]
            bias = bias.view(bias_bc_shape)
            scores = scores + bias

        # Apply attention mask if provided
        if attention_mask is not None:
            attention_mask = attention_mask[..., None, None, :]
            offset = (attention_mask == 0) * -1e8
            scores = scores + offset

        # Normalize with softmax
        attention_weights = torch.softmax(scores, dim=-1)
        self.last_attn_weights = attention_weights.detach()
        
        return attention_weights
    
    def _compute_weighted_values(self, attention_weights, v):
        """Apply attention weights to values.
        Input: attention_weights (*, N_head, q, k), v (*, N_head, k, c)
        Output: (*, N_head, q, c)
        """
        weighted_values = torch.einsum('...qk,...kc->...qc', attention_weights, v)
        return weighted_values
    
    def _rearrange_output(self, output, x):
        """Rearrange output back to original dimensions.
        Input: output (*, N_head, seq, c), x original tensor
        Output: (*, seq, *, N_head*c)
        """
        # Transpose from (*, N_head, q, c) to (*, q, N_head, c)
        output = output.transpose(-3, -2)
        # Flatten heads: (*, q, N_head, c) -> (*, q, N_head*c)
        output = torch.flatten(output, start_dim=-2)
        # Move back to original attention dimension
        output = output.moveaxis(-2, self.attn_dim)
        return output
    
    def _apply_gating_and_output(self, output, x):
        """Apply optional gating and final projection.
        Input: output (*, seq, *, N_head*c), x (*, seq, *, c_in)
        Output: (*, seq, *, c_in)
        """
        if self.gated:
            gate = torch.sigmoid(self.linear_g(x))
            output = gate * output

        final_output = self.linear_o(output)
        return final_output

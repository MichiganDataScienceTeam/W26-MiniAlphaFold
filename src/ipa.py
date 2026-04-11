import torch
import math
from torch import nn

from .geometry import invert_4x4_transform, warp_3d_point


class InvariantPointAttention(nn.Module):
    """Implements invariant point attention, according to Algorithm 22."""

    def __init__(self, c_s, c_z, n_query_points=4, n_point_values=8, N_head=12, c=16):
        super().__init__()
        self.c_s = c_s
        self.c_z = c_z
        self.n_query_points = n_query_points
        self.n_point_values = n_point_values
        self.N_head = N_head
        self.c = c

        self.linear_q        = nn.Linear(c_s, N_head * c, bias=True)
        self.linear_k        = nn.Linear(c_s, N_head * c, bias=True)
        self.linear_v        = nn.Linear(c_s, N_head * c, bias=True)
        self.linear_q_points = nn.Linear(c_s, N_head * n_query_points * 3, bias=True)
        self.linear_k_points = nn.Linear(c_s, N_head * n_query_points * 3, bias=True)
        self.linear_v_points = nn.Linear(c_s, N_head * n_point_values * 3, bias=True)
        self.linear_b        = nn.Linear(c_z, N_head)
    
        self.linear_out = nn.Linear(
            N_head * c
            + N_head * 3 * n_point_values
            + N_head * n_point_values
            + N_head * c_z,
            c_s,
        )
        self.head_weights = nn.Parameter(torch.zeros((N_head,)))
        self.softplus = nn.Softplus()

    def prepare_qkv(self, s):
        """Creates standard and point Q/K/V embeddings for IPA.
        Input: s (torch.tensor, shape (*, N_res, c_s)) - Single representation
        Output: tuple of (q, k, v, qp, kp, vp) - Query/key/value for standard and point dimensions
        """
        batch = s.shape[:-2]
        N_res = s.shape[-2]

        q = self.linear_q(s).view(*batch, N_res, self.N_head, self.c)          # (*, N_res, N_head, c)
        k = self.linear_k(s).view(*batch, N_res, self.N_head, self.c)
        v = self.linear_v(s).view(*batch, N_res, self.N_head, self.c)
        q = q.transpose(-2, -3)   # (*, N_head, N_res, c)
        k = k.transpose(-2, -3)
        v = v.transpose(-2, -3)

        
        # After view: (*, N_res, N_head, n_qp, 3)
        # We want:   (*, N_head, n_qp, N_res, 3)
        def _point_permute(t):
            n = t.ndim
            # Batch indices: 0 .. n-5; then N_res=n-4, H=n-3, P=n-2, xyz=n-1
            return t.permute(*range(n - 4), n - 3, n - 2, n - 4, n - 1)

        qp = _point_permute(
            self.linear_q_points(s).view(*batch, N_res, self.N_head, self.n_query_points, 3)
        )  # (*, N_head, n_qp, N_res, 3)

        kp = _point_permute(
            self.linear_k_points(s).view(*batch, N_res, self.N_head, self.n_query_points, 3)
        )

        vp = _point_permute(
            self.linear_v_points(s).view(*batch, N_res, self.N_head, self.n_point_values, 3)
        )  # (*, N_head, n_pv, N_res, 3)

        return q, k, v, qp, kp, vp

    def compute_attention_scores(self, q, k, qp, kp, z, T):
        """Computes IPA attention scores combining standard QK, bias, and point attention (Algorithm 22).
        Input: q, k (torch.tensor, shape (*, N_head, N_res, c)) - Query/key representations,
               qp, kp (torch.tensor, shape (*, N_head, N_query_points, N_res, 3)) - Query/key points,
               z (torch.tensor, shape (*, N_res, N_res, c_z)) - Pair representation,
               T (torch.tensor, shape (*, N_res, 4, 4)) - Backbone transforms
        Output: torch.tensor of shape (*, N_head, N_res, N_res) - Attention scores
        """
        wc = math.sqrt(2 / (9 * self.n_query_points))
        wl = math.sqrt(1 / 3)

        # q has shape (*, N_head, N_res, c); gamma must broadcast as (*, N_head, 1, 1).
        n_batch = q.ndim - 3
        gamma = self.softplus(self.head_weights).view((1,) * n_batch + (-1, 1, 1))

        # Standard QK term: (..., N_head, N_res_q, N_res_k)
        q_scaled = q / math.sqrt(self.c)
        qk_term = torch.einsum("...hic,...hjc->...hij", q_scaled, k)

        # Pair bias: z (*, N_res, N_res, c_z) → (*, N_head, N_res, N_res)
        bias = self.linear_b(z).movedim(-1, -3)

        # Number of leading batch dims (everything before N_head in qp)
        n_batch = qp.ndim - 4   # qp has (batch..., N_head, N_qp, N_res, 3)

        T_bc = T
        for _ in range(2):
            T_bc = T_bc.unsqueeze(n_batch)  # insert dim at position n_batch

        qp_warped = warp_3d_point(T_bc, qp)   # (*, N_head, N_qp, N_res, 3)
        kp_warped = warp_3d_point(T_bc, kp)

        sq_dist = torch.sum(
            (qp_warped.unsqueeze(-2) - kp_warped.unsqueeze(-3)) ** 2,
            dim=-1,
        )  # (*, N_head, N_qp, N_res_q, N_res_k)

        # Sum over query points: (*, N_head, N_res_q, N_res_k)
        qpkp_term = gamma * wc / 2 * sq_dist.sum(dim=-3)

        att_scores = torch.softmax(wl * (qk_term + bias - qpkp_term), dim=-1)
        return att_scores

    def compute_outputs(self, att_scores, z, v, vp, T):
        """Computes IPA outputs from attention scores and value representations.
        Input: att_scores (torch.tensor, shape (*, N_head, N_res, N_res)) - Attention weights,
               z (torch.tensor, shape (*, N_res, N_res, c_z)) - Pair representation,
               v (torch.tensor, shape (*, N_head, N_res, c)) - Value representation,
               vp (torch.tensor, shape (*, N_head, N_point_values, N_res, 3)) - Point values,
               T (torch.tensor, shape (*, N_res, 4, 4)) - Backbone transforms
        Output: tuple of (v_out, vp_out, vp_out_norm, pairwise_out) - Aggregated outputs
        """
        # Pairwise output: attend over pair features
        # att_scores (*, H, i, j), z (*, i, j, c_z)
        pairwise_out = torch.einsum("...hij,...ijc->...hic", att_scores, z)  # (*, H, N_res, c_z)
        pairwise_out = pairwise_out.transpose(-2, -3).flatten(start_dim=-2)  # (*, N_res, H*c_z)

        # Standard value output
        v_out = torch.einsum("...hij,...hjc->...hic", att_scores, v)
        v_out = v_out.transpose(-2, -3).flatten(start_dim=-2)

        # Point value output
        n_batch_vp = vp.ndim - 4   # number of leading batch dims before (H, P_v, N_res, 3)
        T_bc = T
        for _ in range(2):
            T_bc = T_bc.unsqueeze(n_batch_vp) 

        vp_warped = warp_3d_point(T_bc, vp)  # (*, H, P_v, N_res, 3)

        # Aggregate over key residues
        vp_out = torch.einsum("...hij,...hpjc->...hpic", att_scores, vp_warped)

        T_inv = invert_4x4_transform(T_bc)
        vp_out = warp_3d_point(T_inv, vp_out)

        n = vp_out.ndim
        vp_out = vp_out.permute(*range(n - 4), n - 2, n - 4, n - 3, n - 1)  # (*, N_res, H, P_v, 3)

        vp_out_norm = torch.linalg.norm(vp_out, dim=-1, keepdim=True)
        vp_out_norm = vp_out_norm.flatten(start_dim=-3)
        vp_out = vp_out.flatten(start_dim=-3)

        return v_out, vp_out, vp_out_norm, pairwise_out

    def forward(self, s, z, T):
        """Forward pass for invariant point attention.
        Input: s (torch.tensor, shape (*, N_res, c_s)) - Single representation,
               z (torch.tensor, shape (*, N_res, N_res, c_z)) - Pair representation,
               T (torch.tensor, shape (*, N_res, 4, 4)) - Backbone transforms
        Output: torch.tensor of shape (*, N_res, c_s) - Updated single representation
        """
        q, k, v, qp, kp, vp = self.prepare_qkv(s)
        att_scores = self.compute_attention_scores(q, k, qp, kp, z, T)
        v_out, vp_out, vp_out_norm, pairwise_out = self.compute_outputs(att_scores, z, v, vp, T)
        concat = torch.cat((v_out, vp_out, vp_out_norm, pairwise_out), dim=-1)
        return self.linear_out(concat)

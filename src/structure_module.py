import torch
from torch import nn

from .ipa import InvariantPointAttention
from .geometry import compute_all_atom_coordinates, assemble_4x4_transform, quat_to_3x3_rotation
from .residue_constants import atom_types, restypes
from . import residue_constants


class StructureModuleTransition(nn.Module):
    """
    Implements the transition in the Structure Module (lines 8 and 9 from Algorithm 20).
    """
    
    def __init__(self, c_s):
        super().__init__()
        self.c_s = c_s
        self.linear_1 = nn.Linear(c_s, c_s)
        self.linear_2 = nn.Linear(c_s, c_s)
        self.linear_3 = nn.Linear(c_s, c_s)
        self.dropout = nn.Dropout(p=0.1)
        self.layer_norm = nn.LayerNorm(c_s)
        self.relu = nn.ReLU()

    def forward(self, s):
        s_out = self.linear_1(s)
        s_out = self.relu(s_out)
        s_out = self.linear_2(s_out)
        s_out = self.relu(s_out)
        s_out = self.linear_3(s_out)
        s_out = self.dropout(s_out)
        s_out = s + s_out
        return self.layer_norm(s_out)


class BackboneUpdate(nn.Module):
    """
    Implements the backbone update, according to Algorithm 23.
    """

    def __init__(self, c_s):
        super().__init__()
        self.linear = nn.Linear(c_s, 6)

    def forward(self, s):
        group = self.linear(s)
        quat = torch.cat(
            (torch.ones(group.shape[:-1] + (1,), device=group.device), group[..., :3]),
            dim=-1,
        )
        quat = quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True)
        t = group[..., 3:]
        R = quat_to_3x3_rotation(quat)
        T = assemble_4x4_transform(R, t)
        return T


class AngleResNetLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.linear_1 = nn.Linear(c, c)
        self.linear_2 = nn.Linear(c, c)
        self.relu = nn.ReLU()

    def forward(self, a):
        a_out = self.relu(a)
        a_out = self.linear_1(a_out)
        a_out = self.relu(a_out)
        a_out = self.linear_2(a_out)
        return a + a_out


class AngleResNet(nn.Module):
    def __init__(self, c_s, c, n_torsion_angles=7):
        super().__init__()
        self.n_torsion_angles = n_torsion_angles
        self.linear_in      = nn.Linear(c_s, c)
        self.linear_initial = nn.Linear(c_s, c)
        self.layers         = nn.ModuleList([AngleResNetLayer(c) for _ in range(2)])
        self.linear_out     = nn.Linear(c, 2 * n_torsion_angles)
        self.relu           = nn.ReLU()

    def forward(self, s, s_initial):
        a = self.linear_in(self.relu(s)) + self.linear_initial(self.relu(s_initial))
        for layer in self.layers:
            a = layer(a)
        alpha = self.linear_out(self.relu(a))
        alpha = alpha.view(alpha.shape[:-1] + (self.n_torsion_angles, 2))
        return alpha


class StructureModule(nn.Module):
    """
    Implements the Structure Module according to Algorithm 20.
    """

    def __init__(self, c_s, c_z, n_layer=8, c=128):
        super().__init__()
        self.c_s     = c_s
        self.c_z     = c_z
        self.n_layer = n_layer

        self.layer_norm_s   = nn.LayerNorm(c_s)
        self.layer_norm_z   = nn.LayerNorm(c_z)
        self.linear_in      = nn.Linear(c_s, c_s)
        self.layer_norm_ipa = nn.LayerNorm(c_s)
        self.dropout_s      = nn.Dropout(0.1)
        self.ipa            = InvariantPointAttention(c_s, c_z)
        self.transition     = StructureModuleTransition(c_s)
        self.bb_update      = BackboneUpdate(c_s)
        self.angle_resnet   = AngleResNet(c_s, c)

    def process_outputs(self, T, alpha, F):
        """
        Compute final atom positions, atom mask, and pseudo-beta positions.

        Args:
            T     (*, N_res, 4, 4):            backbone transforms (nanometers)
            alpha (*, N_res, n_torsion, 2):    torsion angles
            F     (*, N_res):                  AA integer labels (0=ALA … 19=VAL)

        Returns:
            final_positions      (*, N_res, 37, 3)  Angstrom
            position_mask        (*, N_res, 37)      bool
            pseudo_beta_positions(*, N_res, 3)       Angstrom
        """
        # Scale translation from nm → Å
        scaled_T = T.clone()
        scaled_T[..., :3, 3] *= 10

        final_positions, position_mask = compute_all_atom_coordinates(scaled_T, alpha, F)

        c_beta_idx = residue_constants.atom_types.index("CB")
        c_alpha_idx = residue_constants.atom_types.index("CA")
        gly_idx = residue_constants.restypes.index("G")

        pseudo_beta_positions = final_positions[..., c_beta_idx, :].clone()
        alpha_positions = final_positions[..., c_alpha_idx, :]
        pseudo_beta_positions[F == gly_idx] = alpha_positions[F == gly_idx]

        return final_positions, position_mask, pseudo_beta_positions

    def forward(self, s, z, F):
        """
        Args:
            s (*, N_res, c_s): single representation (first MSA row from Evoformer)
            z (*, N_res, N_res, c_z): pair representation
            F (*, N_res): AA integer labels

        Returns:
            dict with keys: angles, frames, final_positions, position_mask,
                            pseudo_beta_positions
        """
        N_res     = z.shape[-2]
        batch_dim = s.shape[:-2]
        device    = s.device
        dtype     = s.dtype

        outputs  = {"angles": [], "frames": []}

        s_initial = self.layer_norm_s(s)
        z         = self.layer_norm_z(z)
        s         = self.linear_in(s_initial)
        T         = torch.eye(4, device=device, dtype=dtype).expand(batch_dim + (N_res, 4, 4)).clone()

        for _ in range(self.n_layer):
            s = s + self.ipa(s, z, T)
            s = self.layer_norm_ipa(self.dropout_s(s))
            s = self.transition(s)
            T = T @ self.bb_update(s)
            alpha = self.angle_resnet(s, s_initial)
            outputs["angles"].append(alpha)
            outputs["frames"].append(T)

        outputs["angles"] = torch.stack(outputs["angles"], dim=-4)   # (*, N_layers, N_res, n_torsion, 2)
        outputs["frames"] = torch.stack(outputs["frames"], dim=-4)   # (*, N_layers, N_res, 4, 4)

        final_positions, position_mask, pseudo_beta_positions = self.process_outputs(T, alpha, F)
        outputs["final_positions"]       = final_positions
        outputs["position_mask"]         = position_mask
        outputs["pseudo_beta_positions"] = pseudo_beta_positions

        return outputs

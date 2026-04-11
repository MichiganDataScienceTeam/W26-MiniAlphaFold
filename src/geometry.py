import torch
from torch import nn
from . import residue_constants 
from .residue_constants import rigid_group_atom_position_map, chi_angles_chain, chi_angles_mask

def create_3x3_rotation(ex, ey):
    """Creates rotation matrix by orthonormalizing ex and ey via Gram-Schmidt.
    Input: ex (torch.tensor, shape (*, 3)) - X-axes,
           ey (torch.tensor, shape (*, 3)) - Y-axes
    Output: torch.tensor of shape (*, 3, 3) - Rotation matrices
    """
    
    R = None

    ex = ex / torch.linalg.vector_norm(ex, dim=-1, keepdim=True)
    ey = ey - ex * torch.sum(ex*ey, dim=-1, keepdim=True)
    ey = ey / torch.linalg.vector_norm(ey, dim=-1, keepdim=True)
    ez = torch.linalg.cross(ex, ey, dim=-1)
    R = torch.stack((ex, ey, ez), dim=-1)


    return R

def quat_from_axis(phi, n):
    """Creates quaternion with scalar cos(phi/2) and vector sin(phi/2)*n.
    Input: phi (torch.tensor, shape (*,)) - Angle,
           n (torch.tensor, shape (*, 3)) - Unit vector
    Output: torch.tensor of shape (*, 4) - Quaternion
    """

    q = None

    a = torch.cos(phi/2).unsqueeze(-1)
    v = torch.sin(phi/2).unsqueeze(-1) * n
    q = torch.cat((a, v), dim=-1)

    return q

def quat_mul(q1, q2):
    """
    Batched multiplication of two quaternions.

    Args:
        q1 (torch.tensor): Quaternion of shape (*, 4).
        q2 (torch.tensor): Quaternion of shape (*, 4).

    Returns:
        torch.tensor: Quaternion of shape (*, 4).
    """
    
    a1 = q1[...,0:1] # a1 has shape (*, 1)
    v1 = q1[..., 1:] # v1 has shape (*, 3)
    a2 = q2[...,0:1] # a2 has shape (*, 1)
    v2 = q2[..., 1:] # v2 has shape (*, 3)

    q_out = None

    a_out = a1*a2 - torch.sum(v1*v2, dim=-1, keepdim=True)
    v_out = a1*v2 + a2*v1 + torch.linalg.cross(v1, v2, dim=-1)

    q_out = torch.cat((a_out, v_out), dim=-1)

    return q_out

def conjugate_quat(q):
    """
    Calculates the conjugate of a quaternion, i.e. 
    (a, -v) for q=(a, v).

    Args:
        q (torch.tensor): Quaternion of shape (*, 4).

    Returns:
        torch.tensor: Conjugate quaternion of shape (*, 4).
    """

    q_out = None

    
    q_out = q.clone()
    q_out[..., 1:] = -q_out[..., 1:]


    return q_out

def quat_vector_mul(q, v):
    """Rotates vector by quaternion according to q*v*q' (conjugate rotation).
    Input: q (torch.tensor, shape (*, 4)) - Quaternion,
           v (torch.tensor, shape (*, 3)) - Vector to rotate
    Output: torch.tensor of shape (*, 3) - Rotated vector
    """
    batch_shape = v.shape[:-1]
    v_out = None

    zero_pad = torch.zeros(batch_shape+(1,), device=v.device, dtype=v.dtype)
    padded_v = torch.cat((zero_pad, v), dim=-1)

    q_out = quat_mul(q, quat_mul(padded_v, conjugate_quat(q)))
    v_out = q_out[...,1:]

    return v_out

def quat_to_3x3_rotation(q):
    """Converts quaternion to rotation matrix.
    Input: q (torch.tensor, shape (*, 4)) - Quaternion
    Output: torch.tensor of shape (*, 3, 3) - Rotation matrix
    """

    R = None

    batch_shape = q.shape[:-1]
    eye = torch.eye(3, dtype=q.dtype, device=q.device)
    eye = eye.broadcast_to(batch_shape+(3,3))
    e1 = quat_vector_mul(q, eye[...,0])
    e2 = quat_vector_mul(q, eye[...,1])
    e3 = quat_vector_mul(q, eye[...,2])

    R = torch.stack((e1,e2,e3), dim=-1)
    

    return R

def assemble_4x4_transform(R, t):
    """Assembles rotation matrix R and translation t into 4x4 homogenous transform.
    Input: R (torch.tensor, shape (*, 3, 3)) - Rotation matrix,
           t (torch.tensor, shape (*, 3)) - Translation vector
    Output: torch.tensor of shape (*, 4, 4) - Homogenous transform
    """

    T = None

    batch_shape = t.shape[:-1]

    Rt = torch.cat((R, t[..., None]), dim=-1)
    pad = torch.zeros(batch_shape+(1, 4), device=t.device, dtype=t.dtype)
    pad[..., -1] = 1
    T = torch.cat((Rt, pad), dim=-2)


    return T

def warp_3d_point(T, x):
    """Warps 3D point through homogenous 4x4 transform (pad, transform, unpad).
    Input: T (torch.tensor, shape (*, 4, 4)) - Homogenous transform,
           x (torch.tensor, shape (*, 3)) - 3D points
    Output: torch.tensor of shape (*, 3) - Warped points
    """

    x_warped = None
    device = x.device
    dtype = x.dtype


    pad = torch.ones(x.shape[:-1] + (1,), device=device, dtype=dtype)
    x_padded = torch.cat((x, pad), dim=-1)
    x_warped = torch.einsum('...ij,...j->...i', T, x_padded)
    x_warped = x_warped[..., :3]


    return x_warped
    
    

def create_4x4_transform(ex, ey, translation):
    """Creates 4x4 transform from basis vectors (orthogonalizing ey against ex) and translation.
    Input: ex (torch.tensor, shape (*, 3)) - X-axis basis,
           ey (torch.tensor, shape (*, 3)) - Y-axis basis to orthogonalize,
           translation (torch.tensor, shape (*, 3)) - Translation vector
    Output: torch.tensor of shape (*, 4, 4) - Homogenous transform
    """

    T = None

    R = create_3x3_rotation(ex, ey)
    T = assemble_4x4_transform(R, translation)

    return T
    
def invert_4x4_transform(T):
    """Inverts 4x4 transform (R, t) to (R.T, -R.T @ t).
    Input: T (torch.tensor, shape (*, 4, 4)) - Homogenous transform
    Output: torch.tensor of shape (*, 4, 4) - Inverted transform
    """

    inv_T = None 

    R = T[...,:3,:3]
    t = T[...,:3,3]
    inv_R = R.transpose(-1, -2)
    inv_t = - torch.einsum('...ij,...j', inv_R, t)
    inv_T = assemble_4x4_transform(inv_R, inv_t)

    return inv_T

def makeRotX(phi):
    """Creates 4x4 transform for rotation around X axis with angle (cos(phi), sin(phi)).
    Input: phi (torch.tensor, shape (*, 2)) - Angle as (cos(phi), sin(phi))
    Output: torch.tensor of shape (*, 4, 4) - Rotation transform around X-axis
    """

    batch_shape = phi.shape[:-1]
    device = phi.device
    dtype = phi.dtype
    phi1, phi2 = torch.unbind(phi, dim=-1)
    T = None

    R = torch.zeros(batch_shape+(3,3), device=device, dtype=dtype)
    R[..., 0, 0] = 1
    R[..., 1, 1] = phi1
    R[..., 2, 1] = phi2
    R[..., 1, 2] = -phi2
    R[..., 2, 2] = phi1

    t = torch.zeros(batch_shape+(3,), device=device, dtype=dtype)
    T = assemble_4x4_transform(R, t)


    return T


def calculate_non_chi_transforms():
    """Calculates transforms for local backbone frames (backbone, pre_omega, phi, psi).
    Input: None
    Output: torch.tensor of shape (20, 4, 4, 4) - Transforms for 4 backbone frames across 20 amino acids
    """

    non_chi_transforms = None
    
    backbone_group = torch.eye(4).broadcast_to(20, 4, 4)
    pre_omega_group = torch.eye(4).broadcast_to(20, 4, 4)
    phi_group = torch.zeros((20, 4, 4))
    psi_group = torch.zeros((20, 4, 4))

    for i, atom_positions in enumerate(rigid_group_atom_position_map.values()):
        ex_phi = atom_positions['N'] - atom_positions['CA']
        ey_phi = torch.tensor([1.0, 0.0, 0.0])
        aa_phi_group = create_4x4_transform(
            ex=ex_phi,
            ey=ey_phi,
            translation=atom_positions['N']
        )
        phi_group[i, ...] = aa_phi_group

        ex_psi = atom_positions['C'] - atom_positions['CA']
        ey_psi = atom_positions['CA'] - atom_positions['N']
        aa_psi_group = create_4x4_transform(
            ex=ex_psi,
            ey=ey_psi,
            translation=atom_positions['C']
        )
        psi_group[i, ...] = aa_psi_group
    
    non_chi_transforms = torch.stack(
        (backbone_group, pre_omega_group, phi_group, psi_group),
        dim=1
    )

    # END

    return non_chi_transforms

def calculate_chi_transforms():
    """Calculates transforms for local side-chain frames (chi1, chi2, chi3, chi4).
    Input: None
    Output: torch.tensor of shape (20, 4, 4, 4) - Transforms for 4 chi frames across 20 amino acids
    """

    chi_transforms = None

    # Note: For chi2, chi3 and chi4, ey is the inverse of the previous ex.
    chi_transforms = torch.zeros(20, 4, 4, 4)

    for i, (aa, atom_positions) in enumerate(rigid_group_atom_position_map.items()):
        for j in range(4):
            if not chi_angles_mask[i][j]:
                chi_transforms[i,j] = torch.eye(4)
                continue

            next_atom = chi_angles_chain[aa][j]

            if j==0:
                ex = atom_positions[next_atom] - atom_positions['CA']
                ey = atom_positions['N'] - atom_positions['CA']
            else:
                ex = atom_positions[next_atom]
                ey = torch.tensor([-1.0,0.0,0.0])

            chi_transforms[i,j,...] = create_4x4_transform(
                ex=ex,
                ey=ey,
                translation=atom_positions[next_atom]
            )

    return chi_transforms

def precalculate_rigid_transforms():
    """Calculates all rigid transforms: backbone, pre_omega, phi, psi, chi1-chi4 for all amino acids.
    Input: None
    Output: torch.tensor of shape (20, 8, 4, 4) - All 8 frame transforms for 20 amino acids
    """

    rigid_transforms = None
    
    # Concatenate the non-chi transforms and chi transforms.
    non_chi_transforms = calculate_non_chi_transforms()
    chi_transforms = calculate_chi_transforms()

    rigid_transforms = torch.cat((non_chi_transforms, chi_transforms), dim=1)


    return rigid_transforms

def compute_global_transforms(T, alpha, F):
    """Computes global frames for each amino acid by applying transforms and torsion rotations.
    Input: T (torch.tensor, shape (N_res, 4, 4)) - Global backbone transforms,
           alpha (torch.tensor, shape (N_res, 7, 2)) - Torsion angles as (cos, sin),
           F (torch.tensor, shape (N_res,)) - Amino acid labels (0-19)
    Output: torch.tensor of shape (N_res, 8, 4, 4) - Global frames for all frame groups
    """

    global_transforms = None
    device = T.device
    dtype = T.dtype

    # Construct the global transforms, according to line 1 - line 10 from Algorithm 24.

    alpha = alpha / torch.linalg.vector_norm(alpha, dim=-1, keepdim=True)
    omega, phi, psi, chi1, chi2, chi3, chi4 = torch.unbind(alpha, dim=-2)

    all_rigid_transforms = precalculate_rigid_transforms().to(dtype=dtype, device=device)

    local_transforms = all_rigid_transforms[F]
    global_transforms = torch.zeros_like(local_transforms)

    global_transforms[..., 0, :, :] = T

    for i, ang in zip(range(1, 5), [omega, phi, psi, chi1]):
        global_transforms[..., i, :, :] = \
            T @ local_transforms[..., i, :, :] @ makeRotX(ang)

    for i, ang in zip(range(5, 8), [chi2, chi3, chi4]):
        global_transforms[..., i, :, :] = \
            global_transforms[..., i-1, :, :] @ local_transforms[..., i, :, :] @ makeRotX(ang)

    return global_transforms

def compute_all_atom_coordinates(T, alpha, F):
    """Implements Algorithm 24 from AF paper to compute all atom coordinates from backbone frames and torsion angles.
    Input: T (torch.tensor, shape (N_res, 4, 4)) - Global backbone transforms,
           alpha (torch.tensor, shape (N_res, 7, 2)) - Torsion angles as (cos, sin),
           F (torch.tensor, shape (N_res,)) - Amino acid labels (0-19)
    Output: tuple of (global_positions (N_res, 37, 3), atom_mask (N_res, 37)) - Coordinates and mask
    """

    global_positions, atom_mask = None, None
    device = T.device
    dtype = T.dtype

    global_transforms = compute_global_transforms(T, alpha, F)

    atom_local_positions = residue_constants.atom_local_positions.to(device=device,dtype=dtype)
    atom_frame_inds = residue_constants.atom_frame_inds.to(device=device)

    atom_local_positions = atom_local_positions[F]
    atom_frame_inds = atom_frame_inds[F]


    dim_diff = global_transforms.ndim - atom_frame_inds.ndim
    atom_frame_inds = atom_frame_inds.reshape(atom_frame_inds.shape + (1,) * dim_diff)
    atom_frame_inds = atom_frame_inds.broadcast_to(atom_frame_inds.shape[:-dim_diff] + global_transforms.shape[-dim_diff:])
    atom_frames = torch.gather(global_transforms, dim=-3, index=atom_frame_inds)

    position_pad = torch.ones(atom_local_positions.shape[:-1]+(1,), device=device, dtype=dtype)
    padded_local_positions = torch.cat((atom_local_positions, position_pad), dim=-1)

    global_positions_padded = torch.einsum('...ijk,...ik->...ij', atom_frames, padded_local_positions)
    global_positions = global_positions_padded[...,:3]

    atom_mask = residue_constants.atom_mask.to(alpha.device)[F]

    return global_positions, atom_mask


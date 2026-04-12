import os
import argparse
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR
from src.custom_collate import custom_collate
from torch.optim import Adam
from src.model_utils import (
    build_model, build_distogram_head, run_forward_pass, 
    MODEL_CONFIG_SMALL, compute_pairwise_distances,
    save_checkpoint, load_checkpoint,
)
from src.msa_structure_dataset import MsaStructureDataset

CROP_LEN = 128


class TrainingConfig:
    """Training configuration with validation."""
    
    def __init__(self, manifest, msa_dir, cif_dir, checkpoint_dir, batch_size, 
                 num_epochs, lr, task_type, loss_fn, num_workers=0, save_every=1, 
                 resume_from=None, device=None):
        self.manifest = manifest
        self.msa_dir = msa_dir
        self.cif_dir = cif_dir
        self.checkpoint_dir = checkpoint_dir
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.lr = lr
        self.task_type = task_type
        self.loss_fn = loss_fn
        self.num_workers = num_workers
        self.save_every = save_every
        self.resume_from = resume_from
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self._validate()
    
    def _validate(self):
        """Validate configuration parameters. Raises ValueError if invalid combination."""
        if self.task_type not in ("structure", "distogram"):
            raise ValueError(f"task_type must be 'structure' or 'distogram', got {self.task_type}")
        
        if self.loss_fn not in ("backbone_mse", "fape"):
            raise ValueError(f"loss_fn must be 'backbone_mse' or 'fape', got {self.loss_fn}")
        
        if self.task_type == "distogram" and self.loss_fn == "fape":
            raise ValueError("FAPE loss is only for structure task, use backbone_mse for distogram")


def build_config_from_args(args):
    """Build TrainingConfig from command-line arguments.
    Input: args (argparse.Namespace)
    Output: TrainingConfig instance
    """
    return TrainingConfig(
        manifest=args.manifest,
        msa_dir=args.msa_dir,
        cif_dir=args.cif_dir,
        checkpoint_dir=args.checkpoint_dir,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        lr=args.lr,
        task_type=args.task_type,
        loss_fn=args.loss_fn,
        num_workers=args.num_workers,
        save_every=args.save_every,
        resume_from=args.resume_from,
    )

def crop_sample(sample, max_len=CROP_LEN):
    """Randomly crop all per-residue tensors to at most max_len residues.
    Input: sample (dict), max_len (int)
    Output: cropped sample dict
    """
    n_res = sample["residue_index"].shape[0]
    if n_res <= max_len:
        return sample
    start = torch.randint(0, n_res - max_len + 1, ()).item()
    end = start + max_len
    cropped = {}
    for k, v in sample.items():
        if not isinstance(v, torch.Tensor):
            cropped[k] = v
            continue
        if k in ("target_feat", "aatype", "backbone_coords", "residue_index"):
            cropped[k] = v[start:end]
        elif k in ("msa_feat", "extra_msa_feat"):
            cropped[k] = v[:, start:end, :]
        else:
            cropped[k] = v
    return cropped


def ca_loss(pred, target, mask):
    """MSE loss on C-alpha atoms (index 1 in backbone).
    Input: pred (tensor), target (tensor), mask (tensor)
    Output: scalar loss
    """
    valid = mask & ~torch.isnan(target).any(dim=-1)
    if valid.sum() == 0:
        return pred.sum() * 0.0
    return ((pred[valid] - target[valid]) ** 2).mean()


def backbone_loss(pred, target, mask):
    """MSE loss on full backbone (N, CA, C, O).
    Input: pred (B, N_res, 37, 3), target (B, N_res, 4, 3), mask (B, N_res)
    Output: scalar loss
    """
    backbone_pred = pred[:, :, :4, :]
    backbone_pred_flat = backbone_pred.reshape(-1, 4, 3)
    target_flat = target.reshape(-1, 4, 3)
    mask_flat = mask.reshape(-1)
    
    valid_atoms = ~torch.isnan(target_flat).any(dim=(1, 2))
    valid = mask_flat & valid_atoms
    
    if valid.sum() == 0:
        return pred.sum() * 0.0
    
    return ((backbone_pred_flat[valid] - target_flat[valid]) ** 2).mean()


def fape_loss(pred_positions, pred_frames, target_positions, target_frames, mask, 
              backbone_only=True, clipping_distance=10.0):
    """Frame-Aligned Point Error (FAPE) loss. Measures distances in local coordinate frames.
    Input: pred_positions, pred_frames, target_positions, target_frames, mask (tensors)
    Output: scalar loss
    """
    if pred_positions.shape[2] == 37:
        pred_positions = pred_positions[:, :, :4, :]
    
    batch_size, n_res = mask.shape
    device = pred_positions.device
    
    pred_rot = pred_frames[:, :, :3, :3]
    pred_trans = pred_frames[:, :, :3, 3]
    
    target_rot, target_trans = compute_backbone_frames(target_positions)
    
    pred_pos_centered = pred_positions - pred_trans[:, :, None, :]
    pred_pos_local = torch.einsum('...ij,...kj->...ki', pred_rot, pred_pos_centered)
    
    target_pos_centered = target_positions - target_trans[:, :, None, :]
    target_pos_local = torch.einsum('...ij,...kj->...ki', target_rot, target_pos_centered)
    
    distances = torch.linalg.norm(pred_pos_local - target_pos_local, dim=-1)
    distances_clipped = torch.clamp(distances / clipping_distance, max=1.0)
    
    valid_mask = mask[:, :, None] & ~torch.isnan(target_positions).any(dim=-1)
    
    if valid_mask.sum() == 0:
        return pred_positions.sum() * 0.0
    
    return distances_clipped[valid_mask].mean()


def distogram_loss(pred_logits, target_distances, mask, num_distance_bins=64, max_distance=50.0):
    """Cross-entropy loss on distance bins (distogram).
    Input: pred_logits (B, N_res, N_res, num_bins), target_distances (B, N_res, N_res), mask (B, N_res, N_res)
    Output: scalar loss
    """
    device = target_distances.device
    
    bin_edges = torch.linspace(0, max_distance, num_distance_bins + 1,
                               device=device, dtype=target_distances.dtype)
    target_bins = torch.bucketize(target_distances, bin_edges) - 1
    target_bins = torch.clamp(target_bins, 0, num_distance_bins - 1)
    
    logits_flat = pred_logits.reshape(-1, num_distance_bins)
    targets_flat = target_bins.reshape(-1)
    mask_flat = mask.reshape(-1) if mask is not None else torch.ones_like(targets_flat, dtype=torch.bool)
    
    if mask_flat.sum() == 0:
        return logits_flat.sum() * 0.0
    
    logits_valid = logits_flat[mask_flat]
    targets_valid = targets_flat[mask_flat]
    
    loss = torch.nn.functional.cross_entropy(logits_valid, targets_valid)
    return loss


def compute_backbone_frames(backbone_coords):
    """Compute local reference frames from backbone coordinates.
    Input: backbone_coords (B, N_res, 4, 3) with atoms [N, CA, C, O]
    Output: rotations (B, N_res, 3, 3), translations (B, N_res, 3)
    """
    B, N_res = backbone_coords.shape[:2]
    device = backbone_coords.device
    
    n_pos = backbone_coords[:, :, 0, :]
    ca_pos = backbone_coords[:, :, 1, :]
    c_pos = backbone_coords[:, :, 2, :]
    
    translations = ca_pos
    
    z_axis = c_pos - n_pos
    z_axis = z_axis / (torch.linalg.norm(z_axis, dim=-1, keepdim=True) + 1e-8)
    
    ca_n = n_pos - ca_pos
    ca_c = c_pos - ca_pos
    
    x_axis = ca_c - torch.sum(ca_c * ca_n, dim=-1, keepdim=True) / (torch.linalg.norm(ca_n, dim=-1, keepdim=True) ** 2 + 1e-8) * ca_n
    x_axis = x_axis / (torch.linalg.norm(x_axis, dim=-1, keepdim=True) + 1e-8)
    
    y_axis = torch.linalg.cross(z_axis, x_axis, dim=-1)
    y_axis = y_axis / (torch.linalg.norm(y_axis, dim=-1, keepdim=True) + 1e-8)
    
    z_axis = torch.linalg.cross(x_axis, y_axis, dim=-1)
    
    rotations = torch.stack([x_axis, y_axis, z_axis], dim=-1)
    
    return rotations, translations


def build_models(config):
    """Build and move models to device based on task type.
    Input: config (TrainingConfig)
    Output: embedder, extra_embedder, stack, evoformer, head (nn.Modules)
    """
    if config.task_type == "distogram":
        embedder, extra_embedder, stack, evoformer, head = build_distogram_head(
            config=MODEL_CONFIG_SMALL
        )
    else:
        embedder, extra_embedder, stack, evoformer, head = build_model(
            config=MODEL_CONFIG_SMALL
        )
    
    models = [embedder, extra_embedder, stack, evoformer, head]
    for m in models:
        m.to(config.device)
    
    return embedder, extra_embedder, stack, evoformer, head


def compute_loss(batch, outputs, config):
    """Compute loss based on task type (structure or distogram).
    Input: batch (dict), outputs (dict), config (TrainingConfig)
    Output: scalar loss
    """
    device = config.device
    
    if config.task_type == "distogram":
        backbone_true = batch["backbone_coords"]
        target_distances = compute_pairwise_distances(backbone_true)
        
        res_mask = batch["res_mask"].float()
        pairwise_mask = res_mask.unsqueeze(1) * res_mask.unsqueeze(2)
        pairwise_mask = pairwise_mask.bool()
        
        loss = distogram_loss(
            outputs["logits"],
            target_distances,
            pairwise_mask,
            num_distance_bins=64,
            max_distance=50.0,
        )
    else:
        backbone_pred = outputs["final_positions"][:, :, :4, :]
        backbone_true = batch["backbone_coords"]
        res_mask = batch["res_mask"]

        min_len = min(backbone_pred.shape[1], backbone_true.shape[1])
        backbone_pred = backbone_pred[:, :min_len, :, :]
        backbone_true = backbone_true[:, :min_len, :, :]
        res_mask = res_mask[:, :min_len]

        unknown_mask_masked = batch.get("unknown_mask", torch.zeros_like(res_mask))
        valid_mask = res_mask & ~unknown_mask_masked

        if config.loss_fn == "fape":
            frames_pred = outputs["frames"][:, -1, :min_len, :, :]
            loss = fape_loss(
                outputs["final_positions"][:, :min_len, :, :],
                frames_pred,
                backbone_true,
                None,
                valid_mask,
                backbone_only=True,
                clipping_distance=10.0,
            )
        else:
            loss = backbone_loss(backbone_pred, backbone_true, valid_mask)
    
    return loss


def forward_pass(batch, embedder, extra_embedder, stack, evoformer, head, config):
    """Execute forward pass for current task type.
    Input: batch (dict), models, config (TrainingConfig)
    Output: outputs dict
    """
    m_rep, z = embedder(batch)
    e = extra_embedder(batch)
    z = stack(e, z)
    m_rep, z = evoformer(m_rep, z)

    if config.task_type == "distogram":
        outputs = head(z)
    else:
        s = m_rep[:, 0, :, :]
        aatype_indices = batch["aatype"].argmax(dim=-1).long()
        unknown_mask = aatype_indices >= 20
        F = aatype_indices.clamp(max=19)
        batch["unknown_mask"] = unknown_mask
        outputs = head(s, z, F)
    
    return outputs


def parse_arguments():
    """Parse command-line arguments for training.
    Output: argparse.Namespace with all training configuration options
    """
    parser = argparse.ArgumentParser(
        description="Train AlphaFold model on structure or distogram task"
    )
    
    # Data paths
    parser.add_argument("--manifest", type=str, default="data/train_5000.txt",
                        help="Path to training manifest file")
    parser.add_argument("--msa-dir", type=str, default="data/msa_5000",
                        help="Directory containing MSA files")
    parser.add_argument("--cif-dir", type=str, default="data/mmcif_5000",
                        help="Directory containing CIF structure files")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                        help="Directory to save checkpoints")
    
    # Training parameters
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Batch size for training")
    parser.add_argument("--num-epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="Number of workers for data loading")
    parser.add_argument("--save-every", type=int, default=1,
                        help="Save checkpoint every N epochs")
    
    parser.add_argument("--task-type", type=str, choices=["structure", "distogram"],
                        default="structure", help="Training task type")
    parser.add_argument("--loss-fn", type=str, choices=["backbone_mse", "fape"],
                        default="backbone_mse", help="Loss function (structure only)")
    
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Path to checkpoint to resume from")
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    config = build_config_from_args(args)
    
    print(f"Using device: {config.device}")
    print(f"Task: {config.task_type} | Loss: {config.loss_fn}")

    # Data loading
    dataset = MsaStructureDataset(
        config.manifest, config.msa_dir, config.cif_dir,
        transform=crop_sample,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=custom_collate,
    )

    embedder, extra_embedder, stack, evoformer, head = build_models(config)

    optimizer = Adam(
        [p for m in [embedder, extra_embedder, stack, evoformer, head] 
         for p in m.parameters() if p.requires_grad],
        lr=config.lr,
    )
    scheduler = StepLR(optimizer, step_size=3, gamma=0.5)

    start_epoch = 0
    if config.resume_from and os.path.exists(config.resume_from):
        start_epoch = load_checkpoint(
            config.resume_from,
            embedder, extra_embedder, stack, evoformer, head,
            config.device,
            load_optimizer_state=True,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        print(f"Resumed from {config.resume_from} at epoch {start_epoch}")

    os.makedirs(config.checkpoint_dir, exist_ok=True)

    for epoch in range(start_epoch, config.num_epochs):
        epoch_loss = 0.0
        n_batches = 0

        for batch in dataloader:
            batch = {
                k: v.to(config.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            outputs = forward_pass(batch, embedder, extra_embedder, stack, 
                                  evoformer, head, config)
            loss = compute_loss(batch, outputs, config)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        avg = epoch_loss / max(n_batches, 1)
        print(f"Epoch {epoch + 1:>3}/{config.num_epochs} | avg loss: {avg:.4f} | lr: {scheduler.get_last_lr()[0]:.2e}")

        if (epoch + 1) % config.save_every == 0:
            ckpt_path = os.path.join(config.checkpoint_dir, f"epoch_{epoch + 1:03d}.pt")
            save_checkpoint(
                ckpt_path,
                embedder, extra_embedder, stack, evoformer, head,
                optimizer, scheduler,
                epoch=epoch + 1,
            )
            print(f"  Saved checkpoint → {ckpt_path}")

    final_path = os.path.join(config.checkpoint_dir, "final.pt")
    save_checkpoint(
        final_path,
        embedder, extra_embedder, stack, evoformer, head,
        optimizer, scheduler,
        epoch=config.num_epochs,
    )
    print(f"Training complete. Final checkpoint → {final_path}")

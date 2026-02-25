import argparse
import math
import os
import random
import sys
from pathlib import Path
from datetime import datetime

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import (
    create_features_from_a3m,
    apply_column_mask,
    build_model,
    set_model_device,
    set_model_mode,
    get_all_parameters,
    run_forward_pass,
    batch_to_device,
    read_manifest,
    load_checkpoint,
    save_checkpoint,
)


def evaluate_val(val_paths, models, device, seed=0):
    """Run inference over the full val set and return (mean_loss, mean_acc).
    
    Input: val_paths (list), models (tuple of embedder, extra_embedder, stack, evoformer, head),
           device (torch.device), seed (int)
    Output: (mean_loss, mean_acc)
    """
    embedder, extra_embedder, stack, evoformer, head = models
    set_model_mode(models, "eval")

    losses, accs = [], []
    with torch.no_grad():
        for path in val_paths:
            try:
                batch = create_features_from_a3m(path, seed=seed)
                labels = batch['target_feat'].argmax(dim=-1)  # save true AA before masking
                batch = apply_column_mask(batch)
                
                # Move batch to device
                batch = batch_to_device(batch, device)
                labels = labels.to(device)
                
                logits = run_forward_pass(batch, embedder, extra_embedder, stack, evoformer, head)

                mask = batch['msa_feat'][0, :, 22] == 1.0
                if mask.sum() == 0:
                    continue
                
                # Skip if logits are NaN (numerical instability)
                if torch.isnan(logits).any():
                    continue

                # Only evaluate on valid AA (not gaps/unknown)
                valid_mask = (labels != 20) & mask
                if valid_mask.sum() == 0:
                    continue
                    
                logits_m = logits[0][valid_mask]
                true = labels[valid_mask]
                ce = F.cross_entropy(logits_m, true).item()
                
                # Skip NaN losses
                if not math.isfinite(ce):
                    continue
                
                losses.append(ce)
                accs.append((logits_m.argmax(dim=-1) == true).float().mean().item())
            except Exception as e:
                print(f"  [val] Error at {path}: {e}")
                continue

    set_model_mode(models, "train")

    if not losses:
        return float('nan'), float('nan')
    return sum(losses) / len(losses), sum(accs) / len(accs)


def train(data_path, val_path, num_epochs, patience, accum_steps, checkpoint=None, output_dir=None):
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"weights/mlm/runs/{timestamp}"
    
    print(f"Saving checkpoints to: {output_dir}")
    paths = read_manifest(data_path)
    val_paths = read_manifest(val_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    models = build_model()
    embedder, extra_embedder, stack, evoformer, head = models
    set_model_device(models, device)

    start_epoch = 0
    if checkpoint:
        print(f"Loading checkpoint: {checkpoint}")
        start_epoch = load_checkpoint(checkpoint, embedder, extra_embedder, stack, evoformer, head, device)

    optimizer = torch.optim.AdamW(get_all_parameters(embedder, extra_embedder, stack, evoformer, head), lr=1e-4)

    total_steps  = num_epochs * (len(paths) // accum_steps)
    warmup_steps = min(100, max(1, total_steps // 10))

    # Set up cosine annealing scheduler
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / max(1, warmup_steps)
        progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if checkpoint:
        # Load optimizer/scheduler state from existing checkpoint file
        ckpt = torch.load(checkpoint, map_location=device)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        print(f"Resumed from epoch {start_epoch}")

    best_val_loss = float('inf')
    no_improvement = 0

    for epoch in range(start_epoch, num_epochs):
        random.shuffle(paths)
        epoch_losses = []
        accum_losses = []
        accum_masked = []
        update_count = 0
        samples_since_update = 0

        print(f"\n=== Epoch {epoch + 1}/{num_epochs} ===")

        optimizer.zero_grad()

        for step, path in enumerate(paths):
            # Vary masking seed each epoch so different positions are masked
            seed = epoch * len(paths) + step
            batch = create_features_from_a3m(path, seed=seed)
            labels = batch['target_feat'].argmax(dim=-1)  # save true AA before masking
            batch = apply_column_mask(batch)

            batch = batch_to_device(batch, device)
            labels = labels.to(device)

            logits = run_forward_pass(batch, embedder, extra_embedder, stack, evoformer, head)

            mask = batch['msa_feat'][0, :, 22] == 1.0
            if mask.sum() == 0:
                continue
            
            # Only train on valid AA (not gaps/unknown)
            valid_mask = (labels != 20) & mask
            if valid_mask.sum() == 0:
                continue
                
            n_masked = valid_mask.sum().item()
            loss = F.cross_entropy(logits[0][valid_mask], labels[valid_mask])
            
            epoch_losses.append(loss.item())
            accum_losses.append(loss.item())
            accum_masked.append(n_masked)
            samples_since_update += 1
            (loss / accum_steps).backward()

            # Step optimizer every accum_steps proteins, and flush at end of epoch
            is_last_sample = (step + 1) == len(paths)
            should_update = (samples_since_update >= accum_steps) or is_last_sample
            
            if should_update:
                all_params = get_all_parameters(embedder, extra_embedder, stack, evoformer, head)
                grad_norm = torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                update_count += 1
                optimizer.zero_grad()
                avg_accum_loss = sum(accum_losses) / len(accum_losses) if accum_losses else 0
                avg_masked = sum(accum_masked) / len(accum_masked) if accum_masked else 0
                print(f"  Update {update_count:>5}  loss: {avg_accum_loss:.4f}  grad_norm: {grad_norm:.2e}  masked: {avg_masked:.0f}  lr: {scheduler.get_last_lr()[0]:.2e}")
                accum_losses = []
                accum_masked = []
                samples_since_update = 0

        avg_train_loss = sum(epoch_losses) / len(epoch_losses)
        val_loss, val_acc = evaluate_val(val_paths, models, device, seed=epoch)
        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improvement = 0
            save_checkpoint(
                f'{output_dir}/checkpoint_best.pt',
                embedder, extra_embedder, stack, evoformer, head, optimizer, scheduler, epoch + 1
            )
            marker = "  [best]"
        else:
            no_improvement += 1
            marker = f"  [no improvement {no_improvement}/{patience}]"

        save_checkpoint(
            f'{output_dir}/checkpoint_epoch{epoch + 1}.pt',
            embedder, extra_embedder, stack, evoformer, head, optimizer, scheduler, epoch + 1
        )

        print(f"\n  epoch {epoch + 1}  "
              f"avg_train_loss: {avg_train_loss:.4f}  |  "
              f"val_loss: {val_loss:.4f}  val_acc: {val_acc:.3f}{marker}")

        if no_improvement >= patience:
            print(f"\nEarly stopping: val loss has not improved for {patience} epochs.")
            break

    print("\nTraining complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AlphaFold-MDST MLM task")
    parser.add_argument(
        "--data", default="data/train.txt",
        help="Manifest file for training (default: data/train.txt)"
    )
    parser.add_argument(
        "--val-data", default="data/val.txt",
        help="Manifest file for validation (default: data/val.txt)"
    )
    parser.add_argument(
        "--epochs", type=int, default=30,
        help="Maximum number of training epochs (default: 30)"
    )
    parser.add_argument(
        "--patience", type=int, default=3,
        help="Early stopping patience: stop after N epochs with no val improvement (default: 3)"
    )
    parser.add_argument(
        "--accum-steps", type=int, default=32,
        help="Gradient accumulation steps — effective batch size (default: 32)"
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="Path to checkpoint to resume from (optional)"
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Directory to save checkpoints (default: weights/mlm/runs/TIMESTAMP)"
    )
    args = parser.parse_args()
    train(args.data, args.val_data, args.epochs, args.patience, args.accum_steps, args.checkpoint, args.output_dir)

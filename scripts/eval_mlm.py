import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import (
    create_features_from_a3m,
    build_model,
    batch_to_device,
    run_forward_pass,
    set_model_device,
    set_model_mode,
    load_checkpoint,
)
from src.feature_extraction import _restypes_with_x

# 23 output classes: 20 AAs + X + gap + [MASK]
AA_LABELS = _restypes_with_x + ["-", "[MASK]"]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def run_inference(batch, embedder, extra_embedder, stack, evoformer, head):
    device = next(embedder.parameters()).device
    batch = batch_to_device(batch, device)
    with torch.no_grad():
        logits = run_forward_pass(batch, embedder, extra_embedder, stack, evoformer, head)
    return logits  # (N_seq, N_res, 23)


def _get_masked_tensors(logits, batch):
    """
    Extract and return common batch/logits tensors for masked positions.
    
    Output: (labels, mask, logits_m, true, masked_pos)
        - labels: target AA indices (N_res,)
        - mask: boolean mask for masked positions (N_res,)
        - logits_m: logits at masked positions (n_masked, 23)
        - true: true AA indices at masked positions (n_masked,)
        - masked_pos: original residue indices of masked positions
    """
    labels = batch["target_feat"].argmax(dim=-1)
    mask = batch["msa_feat"][0, :, 22] == 1.0
    if mask.sum() == 0:
        return None
    logits_m = logits[0][mask]
    true = labels[mask]
    masked_pos = mask.nonzero(as_tuple=True)[0]
    return labels, mask, logits_m, true, masked_pos


def _masked_metrics(logits, batch):
    """Return (acc_top1, acc_top3, ce, n_masked, top3_idx, top3_vals, true_labels, positions) for the first sequence, or None if no mask."""
    result = _get_masked_tensors(logits, batch)
    if result is None:
        return None
    labels, mask, logits_m, true, masked_pos = result
    n_masked = mask.sum().item()
    
    # Top-1 accuracy
    preds = logits_m.argmax(dim=-1)
    acc_top1 = (preds == true).float().mean().item()
    
    # Top-3 accuracy and indices
    probs = F.softmax(logits_m, dim=-1)
    top3_vals, top3_idx = probs.topk(3, dim=-1)
    acc_top3 = (top3_idx == true.unsqueeze(-1)).any(dim=-1).float().mean().item()
    
    ce = F.cross_entropy(logits_m, true).item()
    
    return acc_top1, acc_top3, ce, n_masked, top3_idx, top3_vals, true, masked_pos

def evaluate_predictions(logits, batch):
    """Print accuracy / perplexity and a per-position top-3 table."""
    result = _masked_metrics(logits, batch)
    if result is None:
        print("No masked positions in this sample.")
        return None, None, None
    acc_top1, acc_top3, ce, n_masked, top3_idx, top3_vals, true, masked_pos = result
    perplexity = float(np.exp(ce))

    print("\n=== Prediction Metrics ===")
    print(f"  Masked positions : {n_masked}")
    print(f"  Top-1 accuracy   : {acc_top1:.3f}  ({int(acc_top1 * n_masked)}/{n_masked})")
    print(f"  Top-3 accuracy   : {acc_top3:.3f}  ({int(acc_top3 * n_masked)}/{n_masked})")
    print(f"  Cross-entropy    : {ce:.4f}")
    print(f"  Perplexity       : {perplexity:.2f}")

    # Get top-1 predictions for tick marks
    preds = top3_idx[:, 0]

    print("\n=== Top-3 Predictions at Masked Positions (first 20) ===")
    print(f"{'Pos':>5}  {'True':>5}  "
          f"{'Pred1':>10}  {'Pred2':>10}  {'Pred3':>10}")
    for i, pos in enumerate(masked_pos[:20]):
        true_aa = AA_LABELS[true[i].item()]
        p = [f"{AA_LABELS[top3_idx[i, k].item()]}({top3_vals[i, k]:.2f})"
             for k in range(3)]
        tick = "v" if preds[i] == true[i] else "x"
        print(f"{pos.item():>5}  {true_aa:>5}  "
              f"{p[0]:>10}  {p[1]:>10}  {p[2]:>10}  {tick}")
    if len(masked_pos) > 20:
        print(f"  ... ({len(masked_pos) - 20} more masked positions)")

    return acc_top1, acc_top3, perplexity


def eval_split(manifest_path, embedder, extra_embedder, stack, evoformer, head,
               seed=1204, out_dir=None):
    """
    Iterate over every .a3m path in a manifest file and collect per-protein
    accuracy and cross-entropy, then print aggregate statistics and save analysis plots.
    """
    with open(manifest_path) as f:
        paths = [l.strip() for l in f if l.strip()]

    print(f"\nEvaluating {len(paths)} proteins from {manifest_path} ...")

    accs_top1, accs_top3, ces = [], [], []
    all_true, all_pred = [], []  # For amino acid associations plot
    skipped = 0

    for i, path in enumerate(paths):
        try:
            batch = create_features_from_a3m(path, seed=seed)
            logits = run_inference(batch, embedder, extra_embedder, stack, evoformer, head)
            result = _masked_metrics(logits, batch)
            if result is None:
                skipped += 1
                continue
            acc_top1, acc_top3, ce, n_masked, top3_idx, top3_vals, true, positions = result
            accs_top1.append(acc_top1)
            accs_top3.append(acc_top3)
            ces.append(ce)
            
            # Collect for amino acid associations plot
            preds = top3_idx[:, 0]  # Top-1 predictions
            all_true.extend(true.cpu().numpy())
            all_pred.extend(preds.cpu().numpy())
                    
        except Exception as e:
            print(f"  [skip] {path}: {e}")
            skipped += 1
            continue

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(paths)}  "
                  f"acc={np.mean(accs_top1):.3f}  perplexity={np.exp(np.mean(ces)):.2f}")

    if not accs_top1:
        print("No valid proteins evaluated.")
        return

    accs_top1 = np.array(accs_top1)
    accs_top3 = np.array(accs_top3)
    ces = np.array(ces)
    perps = np.exp(ces)

    print(f"\n=== Aggregate Results ({len(accs_top1)} proteins, {skipped} skipped) ===")
    print(f"  Top-1 Accuracy  : {accs_top1.mean():.3f} ± {accs_top1.std():.3f}  "
          f"[min {accs_top1.min():.3f}, max {accs_top1.max():.3f}]")
    print(f"  Top-3 Accuracy  : {accs_top3.mean():.3f} ± {accs_top3.std():.3f}  "
          f"[min {accs_top3.min():.3f}, max {accs_top3.max():.3f}]")
    print(f"  Perplexity      : {perps.mean():.2f} ± {perps.std():.2f}  "
          f"[min {perps.min():.2f}, max {perps.max():.2f}]")
    print(f"  Cross-entropy   : {ces.mean():.4f} ± {ces.std():.4f}")

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        _save_amino_acid_associations(all_true, all_pred, out_dir)


def _save_amino_acid_associations(all_true, all_pred, out_dir):
    """
    For each amino acid, show what it is most commonly predicted as (top 3).
    Creates a grid of bar charts showing prediction distributions.
    
    Input: all_true (list of true AA indices), all_pred (list of predicted AA indices)
    Output: saves visualization as amino_acid_associations.png
    """
    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    
    aa_predictions = {}  # {true_aa: {pred_aa: count}}
    for true_aa, pred_aa in zip(all_true, all_pred):
        if true_aa >= 20:  # Skip non-standard AAs
            continue
        if true_aa not in aa_predictions:
            aa_predictions[true_aa] = {}
        aa_predictions[true_aa][pred_aa] = aa_predictions[true_aa].get(pred_aa, 0) + 1

    aa_associations = {}
    for true_aa in range(20):
        if true_aa not in aa_predictions:
            aa_associations[true_aa] = []
            continue
        
        preds = aa_predictions[true_aa]
        total = sum(preds.values())
        # Sort by count, take top 3
        top3 = sorted(preds.items(), key=lambda x: x[1], reverse=True)[:3]
        aa_associations[true_aa] = [(pred_aa, count/total) for pred_aa, count in top3]
    
    # Create visualization: one row per amino acid showing its top 3 predictions
    n_aa = 20
    cols = 4
    rows = (n_aa + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(14, 12))
    axes = axes.flatten()
    
    aa_names = AA_LABELS[:20]
    
    for aa_idx in range(n_aa):
        ax = axes[aa_idx]
        
        if aa_idx not in aa_associations or not aa_associations[aa_idx]:
            ax.text(0.5, 0.5, f"{aa_names[aa_idx]}\nNo data", 
                   ha='center', va='center', fontsize=10)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            continue
        
        top3 = aa_associations[aa_idx]
        pred_aas = [AA_LABELS[p[0]][:1] for p in top3]
        fracs = [p[1] for p in top3]
        
        colors = [plt.cm.Blues(f + 0.3) for f in fracs]
        
        bars = ax.barh(range(len(pred_aas)), fracs, color=colors, edgecolor='black', linewidth=0.8)
        ax.set_yticks(range(len(pred_aas)))
        ax.set_yticklabels(pred_aas, fontsize=10, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.set_xlabel('Frequency', fontsize=8)
        
        # Add percentage labels on bars
        for i, (bar, frac) in enumerate(zip(bars, fracs)):
            ax.text(frac + 0.02, bar.get_y() + bar.get_height()/2, 
                   f'{frac*100:.1f}%', va='center', fontsize=8)
        
        ax.set_title(f"{aa_names[aa_idx]} → Top 3 predictions", fontsize=10, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_aa, len(axes)):
        axes[idx].axis('off')
    
    fig.suptitle('Amino Acid Prediction Associations\n(What each AA is most commonly predicted as)', 
                fontsize=13, fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(out_dir, "amino_acid_associations.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Amino acid associations saved: {save_path}")
    plt.close()



def _get_row_attn(stack):
    """
    Collect last_attn_weights from MSARowAttentionWithPairBias in each block.
    Works with both ExtraMsaStack and EvoformerStack.
    Returns a list of (block_idx, attn_tensor) for blocks that have data.
    attn shape: (N_seq, N_head, N_res, N_res)
    """
    result = []
    for i, block in enumerate(stack.blocks):
        attn = block.msa_att_row.mha.last_attn_weights
        if attn is not None and attn.numel() > 0:
            result.append((i, attn.cpu()))
    return result


def plot_avg_attention(stack, protein_name, out_dir, label=""):
    """
    One subplot per block showing attention averaged over sequences and heads.
    Saved as <protein_name>_attn_avg[_label].png
    """
    attn_list = _get_row_attn(stack)
    if not attn_list:
        print("No row-attention weights captured (MSA may be empty).")
        return

    n = len(attn_list)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), squeeze=False)
    axes = axes[0]

    for ax, (block_idx, attn) in zip(axes, attn_list):
        avg = attn.mean(dim=(0, 1)).numpy()
        im = ax.imshow(avg, cmap="viridis", aspect="auto")
        ax.set_title(f"Block {block_idx + 1}", fontsize=11)
        ax.set_xlabel("Key residue")
        ax.set_ylabel("Query residue")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    title_label = f" ({label})" if label else ""
    fig.suptitle(
        f"MSA Row Attention — avg over heads & seqs\n{protein_name}{title_label}",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    suffix = f"_{label}" if label else ""
    save_path = os.path.join(out_dir, f"{protein_name}_attn_avg{suffix}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nAverage attention map saved: {save_path}")
    plt.close()


def plot_prediction_summary(logits, batch, protein_name, out_dir):
    """
    Bar chart showing top-3 predicted probabilities at each masked position.
    Each position has 3 grouped bars labeled with the amino acid they represent.
    Blue bar = correct prediction, Red bar = incorrect prediction.
    """
    result = _get_masked_tensors(logits, batch)
    if result is None:
        return
    _, _, logits_m, true, masked_pos = result
    
    probs = F.softmax(logits_m, dim=-1)
    top3_vals, top3_idx = probs.topk(3, dim=-1)
    
    top_k_probs = [top3_vals[:, k].detach().cpu().numpy() for k in range(3)]
    top_k_aa = [top3_idx[:, k].detach().cpu().numpy() for k in range(3)]
    true_np = true.detach().cpu().numpy()
    positions_np = masked_pos.detach().cpu().numpy()
    n_pos = len(positions_np)
    
    # Limit to first 20 positions for clarity
    max_display = 20
    if n_pos > max_display:
        top_k_probs = [p[:max_display] for p in top_k_probs]
        top_k_aa = [a[:max_display] for a in top_k_aa]
        true_np = true_np[:max_display]
        positions_np = positions_np[:max_display]
    
    top_k_colors = [[("steelblue" if aa == t else "salmon") for aa, t in zip(top_k_aa[k], true_np)]
                    for k in range(3)]
    
    _, ax = plt.subplots(figsize=(max(12, len(top_k_probs[0]) * 0.6), 5.5))
    
    x = np.arange(len(top_k_probs[0]))
    width = 0.25
    
    bars_list = []
    for k in range(3):
        bars = ax.bar(x + (k - 1) * width, top_k_probs[k], width, 
                     label=f"Top-{k+1}", color=top_k_colors[k], 
                     alpha=0.9, edgecolor="black", linewidth=0.5)
        bars_list.append(bars)
    
    # Add amino acid labels on top of each bar
    for k, bars in enumerate(bars_list):
        for bar, aa_idx in zip(bars, top_k_aa[k]):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                    AA_LABELS[aa_idx][:1],
                    ha='center', va='bottom', fontsize=7, fontweight='bold')
    
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{pos}\n{AA_LABELS[t]}" for pos, t in zip(positions_np, true_np)],
        fontsize=7
    )
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Residue position (true AA below)", fontsize=10)
    ax.set_ylabel("Predicted probability", fontsize=10)
    title = f"MLM Top-3 Prediction Confidence — {protein_name}\n"
    if n_pos > max_display:
        title += f"Showing first {max_display}/{n_pos} masked positions\n"
    title += "Labels show predicted amino acid"
    ax.set_title(title, fontsize=11, fontweight="bold")
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='steelblue', edgecolor='black', label='Correct prediction'),
        Patch(facecolor='salmon', edgecolor='black', label='Incorrect prediction'),
        plt.Line2D([0], [0], color='gray', linestyle='--', linewidth=0.8, label='random baseline (1/20)')
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc="upper right")
    ax.axhline(1 / 20, color="gray", linestyle="--", linewidth=0.8)
    
    plt.tight_layout()
    save_path = os.path.join(out_dir, f"{protein_name}_predictions.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Prediction summary saved:      {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="run inference on held-out test data"
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "a3m", nargs="?", default=None,
        help="Path to a single .a3m file (single-protein mode)"
    )
    input_group.add_argument(
        "--split", metavar="MANIFEST",
        help="Path to a manifest file (.txt) for aggregate evaluation over a split"
    )

    parser.add_argument(
        "--checkpoint", "-c", default="weights/mlm/checkpoint_best.pt",
        help="Path to model checkpoint (.pt) saved by train_mlm.py (default: weights/mlm/checkpoint_best.pt)"
    )
    parser.add_argument(
        "--seed", type=int, default=1204,
        help="Seed for create_features_from_a3m (controls masking)"
    )
    parser.add_argument(
        "--block", type=int, default=0,
        help="Block index (0-based) for per-head attention plot (single-protein mode)"
    )
    parser.add_argument(
        "--out-dir", "-o", default=".",
        help="Directory to write output plots (single-protein mode)"
    )
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")
    embedder, extra_embedder, stack, evoformer, head = build_model()
    set_model_device([embedder, extra_embedder, stack, evoformer, head], device)
    if args.checkpoint:
        if os.path.exists(args.checkpoint):
            load_checkpoint(args.checkpoint, embedder, extra_embedder, stack, evoformer, head, device)
        else:
            print(f"Warning: checkpoint not found at {args.checkpoint}, "
                  "using random weights.")
    else:
        print("No checkpoint provided — using random weights.")

    set_model_mode([embedder, extra_embedder, stack, evoformer, head], mode="eval")

    if args.split:
        os.makedirs(args.out_dir, exist_ok=True)
        eval_split(args.split, embedder, extra_embedder, stack, evoformer, head,
                   seed=args.seed, out_dir=args.out_dir)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    protein_name = os.path.splitext(os.path.basename(args.a3m))[0]

    print(f"\nProcessing: {args.a3m}")
    batch = create_features_from_a3m(args.a3m, seed=args.seed)
    N_res = batch["target_feat"].shape[0]
    print(f"  Sequence length : {N_res} residues")
    print(f"  MSA clusters    : {batch['msa_feat'].shape[0]}")
    print(f"  Extra MSA seqs  : {batch['extra_msa_feat'].shape[0]}")

    logits = run_inference(batch, embedder, extra_embedder, stack, evoformer, head)

    evaluate_predictions(logits, batch)
    plot_avg_attention(evoformer, protein_name, args.out_dir, label="evoformer")
    plot_prediction_summary(logits, batch, protein_name, args.out_dir)


if __name__ == "__main__":
    main()

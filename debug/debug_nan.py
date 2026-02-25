import sys
from pathlib import Path
import torch


sys.path.insert(0, str(Path(__file__).parent.parent))

from src import (
    create_features_from_a3m,
    apply_column_mask,
)
from src.model_utils import (
    build_model,
    set_model_device,
    set_model_mode,
    batch_to_device,
    load_checkpoint,
)

torch.autograd.set_detect_anomaly(True)

device = torch.device('cpu')

embedder, extra_embedder, stack, evoformer, head = build_model()
set_model_device([embedder, extra_embedder, stack, evoformer, head], device)
set_model_mode([embedder, extra_embedder, stack, evoformer, head], mode="eval")

try:
    epoch = load_checkpoint(
        "weights/mlm/checkpoint_best.pt",
        embedder, extra_embedder, stack, evoformer, head,
        device
    )
    print(f"Loaded checkpoint from epoch {epoch}")
except Exception as e:
    print(f"No checkpoint loaded: {e}")

def tensor_stats(t, name):
    """Print tensor statistics."""
    if t is None:
        print(f"  {name}: None")
        return
    
    has_nan = torch.isnan(t).any().item()
    has_inf = torch.isinf(t).any().item()
    
    if has_nan or has_inf or t.numel() == 0:
        print(f"  {name}: shape={t.shape}, HAS_NAN={has_nan}, HAS_INF={has_inf}, numel={t.numel()}")

protein_path = 'data/msa_5000/6s95_A.a3m'

print(f"\n{'='*80}")
print(f"Debugging: {protein_path}")
print(f"{'='*80}\n")

with torch.no_grad():
    try:
        batch = create_features_from_a3m(protein_path, seed=0)
        batch = apply_column_mask(batch)
        batch = batch_to_device(batch, device)
        
        print("Input batch shapes:")
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                print(f"  {k}: {v.shape}")
        
        print("\n[1] InputEmbedder")
        m_rep, z = embedder(batch)
        tensor_stats(m_rep, "m_rep")
        tensor_stats(z, "z")

        print("\n[2] ExtraMsaEmbedder")
        e = extra_embedder(batch)
        tensor_stats(e, "e")
        
        print("\n[3] ExtraMsaStack")
        for block_idx, block in enumerate(stack.blocks):
            print(f"\n  Block {block_idx}:")
            try:
                e, z = block(e, z)
                tensor_stats(e, "e (after block)")
                tensor_stats(z, "z (after block)")
            except Exception as ex:
                print(f"    ERROR in block {block_idx}: {ex}")
                break
        
        print("\n[4] EvoformerStack")
        for block_idx, block in enumerate(evoformer.blocks):
            print(f"\n  Block {block_idx}:")
            try:
                m_rep, z = block(m_rep, z)
                tensor_stats(m_rep, "m_rep (after block)")
                tensor_stats(z, "z (after block)")
            except Exception as ex:
                print(f"    [ERROR] in block {block_idx}: {ex}")
                break
        
        print("\n[5] MLMPredictionHead")
        logits = head(m_rep)
        tensor_stats(logits, "logits")
        
        if torch.isnan(logits).any():
            print("\n NaN detected in logits")
        else:
            print("\n  No NaN in logits")
    
    except Exception as e:
        print(f"\n[ERROR] Exception during forward pass:\n{e}")
        import traceback
        traceback.print_exc()

print(f"\n{'='*80}")

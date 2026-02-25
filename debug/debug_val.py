import torch
import torch.nn.functional as F
import math
from input_embedder import InputEmbedder
from extra_msa_stack import ExtraMsaStack, ExtraMsaEmbedder
from evoformer import EvoformerStack
from prediction_head import MLMPredictionHead
from feature_extraction import create_features_from_a3m, apply_column_mask

val_path = "data/val.txt"
with open(val_path) as f:
    val_paths = [l.strip() for l in f if l.strip()][:1]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

embedder = InputEmbedder(c_m=32, c_z=16, tf_dim=21)
extra_embedder = ExtraMsaEmbedder(f_e=25, c_e=32)
stack = ExtraMsaStack(c_e=32, c_z=16, num_blocks=2)
evoformer = EvoformerStack(c_m=32, c_z=16, num_blocks=2)
head = MLMPredictionHead(c_m=32)

for m in [embedder, extra_embedder, stack, evoformer, head]:
    m.to(device)
    m.eval()

print(f"\nTesting validation on: {val_paths[0]}")

with torch.no_grad():
    for path in val_paths:
        try:
            batch = create_features_from_a3m(path, seed=0)
            labels = batch['target_feat'].argmax(dim=-1)
            print(f"Before masking:")
            print(f"  target_feat shape: {batch['target_feat'].shape}")
            print(f"  labels shape: {labels.shape}")
            print(f"  labels unique values: {labels.unique()}")
            print(f"  labels[:20]: {labels[:20]}")
            
            batch = apply_column_mask(batch)
            print(f"\nAfter masking:")
            print(f"  target_feat shape: {batch['target_feat'].shape}")
            
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            labels = labels.to(device)
            
            m_rep, z = embedder(batch)
            e = extra_embedder(batch)
            z = stack(e, z)
            m_rep, z = evoformer(m_rep, z)
            logits = head(m_rep)
            
            print(f"\nLogits shape: {logits.shape}")
            print(f"Logits[0, :5, :]: {logits[0, :5, :]}")
            
            mask = batch['msa_feat'][0, :, 22] == 1.0
            print(f"\nMask (feature 22):")
            print(f"  mask shape: {mask.shape}")
            print(f"  mask sum: {mask.sum()} positions masked")
            print(f"  mask indices: {mask.nonzero(as_tuple=True)[0][:10]}")
            
            logits_m = logits[0][mask]
            true = labels[mask]
            
            print(f"\nFiltered:")
            print(f"  logits_m shape: {logits_m.shape}")
            print(f"  true shape: {true.shape}")
            print(f"  true values[:10]: {true[:10]}")
            print(f"  true unique: {true.unique()}")
            
            preds = logits_m.argmax(dim=-1)
            acc = (preds == true).float().mean().item()
            ce = F.cross_entropy(logits_m, true).item()
            
            print(f"\nResults:")
            print(f"  Cross-entropy loss: {ce:.4f}")
            print(f"  Accuracy: {acc:.4f}")
            print(f"  Predictions[:10]: {preds[:10]}")
            print(f"  True[:10]: {true[:10]}")
            print(f"  Match[:10]: {(preds[:10] == true[:10]).int()}")
            
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()

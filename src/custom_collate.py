"""Functions for batching the structures and info together for training"""
import torch
import numpy as np


_PADDING_SCHEMA = {
    # MSA cluster features
    "msa_feat":             (1, 0.0),
    # Extra MSA features
    "extra_msa_feat":       (1, 0.0),
    # Target one-hot
    "target_feat":          (0, 0.0),
    # Same tensor aliased as aatype in the dataset
    "aatype":               (0, 0.0),
    # Backbone N/CA/C/O
    "backbone_coords":      (0, float("nan")),
    # Residue indices
    "residue_index":        (0, 0.0),
}

# Axes that are variable across samples in addition to the residue axis
# are padded to the per-batch max BEFORE the residue axis is padded
# ie Key -> axis index that may vary
_EXTRA_VARIABLE_AXES = {
    "msa_feat":       (0, 0.0),   # N_clust axis
    "extra_msa_feat": (0, 0.0),   # N_extra axis
}


def _pad_tensor(v, res_axis, target_len, pad_value):
    """Creates pads the tensors according to the above schema"""
    pad_len = target_len - v.shape[res_axis]
    if pad_len == 0:
        return v
    n_axes = v.ndim
    pad_spec = [0, 0] * n_axes
    right_idx = 2 * (n_axes - 1 - res_axis)
    pad_spec[right_idx + 1] = pad_len
    return torch.nn.functional.pad(v, pad_spec, value=pad_value)


def custom_collate(batch):
    """
    Collate a list of sample dicts into a batched dict for batch training
    """
    if len(batch) == 0:
        raise ValueError("[custom_collate] Empty batch!")
    
    collated = {}
    keys = list(batch[0].keys())

    max_n_res = 0
    max_extra_axes = {}   # key -> max size along extra axis

    for key, (res_axis, _) in _PADDING_SCHEMA.items():
        if key not in keys:
            continue
        for sample in batch:
            v = sample[key]
            length = v.shape[res_axis] if hasattr(v, "shape") else 0
            max_n_res = max(max_n_res, length)

        if key in _EXTRA_VARIABLE_AXES:
            extra_axis, _ = _EXTRA_VARIABLE_AXES[key]
            max_extra = max(sample[key].shape[extra_axis] for sample in batch
                            if hasattr(sample[key], "shape"))
            max_extra_axes[key] = max_extra

    if max_n_res == 0:
        raise ValueError(f"[custom_collate] All samples have 0 residues! Batch: {[s.get('chain_id', '?') for s in batch]}")

    schema_keys_present = set()
    for key, (res_axis, pad_value) in _PADDING_SCHEMA.items():
        if key not in keys:
            continue
        schema_keys_present.add(key)
        tensors = []
        for sample in batch:
            v = sample[key]
            if isinstance(v, np.ndarray):
                v = torch.from_numpy(v)
            if v.is_floating_point():
                v = v.float()

            # Pad extra variable axis first
            if key in _EXTRA_VARIABLE_AXES:
                extra_axis, extra_pad_val = _EXTRA_VARIABLE_AXES[key]
                v = _pad_tensor(v, extra_axis, max_extra_axes[key], extra_pad_val)

            # Pad residue axis
            v = _pad_tensor(v, res_axis, max_n_res, pad_value)
            tensors.append(v)

        collated[key] = torch.stack(tensors)   # (B, ...)

    for key in keys:
        if key in schema_keys_present:
            continue
        values = [sample[key] for sample in batch]
        if isinstance(values[0], (np.ndarray, torch.Tensor)):
            arr = [torch.as_tensor(v) for v in values]
            try:
                collated[key] = torch.stack(arr)
            except RuntimeError:
                print(f"[custom_collate] WARNING: cannot stack '{key}' "
                      f"(shapes {[v.shape for v in arr]}). Collecting as list.")
                collated[key] = values
        else:
            collated[key] = values

    if "backbone_coords" in collated:
        bc = collated["backbone_coords"]          # (B, N_res, 4, 3)
        collated["res_mask"] = ~torch.isnan(bc).all(dim=-1).all(dim=-1)   # (B, N_res)
        collated["ca_coords"] = bc[:, :, 1, :]   # (B, N_res, 3)

    #print("[custom_collate] Batch tensor shapes:")
    #for k, v in collated.items():
    #    if isinstance(v, torch.Tensor):
    #        print(f"  {k}: {v.shape}")

    return collated

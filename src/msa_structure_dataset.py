"""Dataset Class for MSA and Structure info"""
import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
from biotite.structure.io import load_structure
from src.feature_extraction import create_features_from_a3m


class MsaStructureDataset(Dataset):
    """
    Dataset for paired MSA and structure files.
    """
    def __init__(self, manifest, msa_dir, cif_dir, transform=None):
        if isinstance(manifest, str):
            with open(manifest) as f:
                self.chain_ids = [line.strip() for line in f if line.strip()]
        else:
            self.chain_ids = manifest
        self.msa_dir = Path(msa_dir)
        self.cif_dir = Path(cif_dir)
        self.transform = transform

    def __len__(self):
        return len(self.chain_ids)


    def __getitem__(self, idx):
        chain_id = self.chain_ids[idx]
        msa_path = self.msa_dir / f"{chain_id}.a3m"
        cif_path = self.cif_dir / f"{chain_id}.cif"

        msa_features = create_features_from_a3m(str(msa_path))

        pdbid, chain = chain_id.split('_')
        struct = load_structure(str(cif_path), extra_fields=["b_factor"], model=1)
        # Filter for the correct chain and backbone atoms (N, CA, C, O)
        struct = struct[struct.chain_id == chain]
        backbone_names = np.array(["N", "CA", "C", "O"])
        backbone_mask = np.isin(struct.atom_name, backbone_names)
        backbone_atoms = struct[backbone_mask]
        # Group by residue, order: N, CA, C, O
        res_ids = backbone_atoms.res_id
        unique_res_ids = np.unique(res_ids)
        backbone_coords = []
        for res_id in unique_res_ids:
            atoms_in_res = backbone_atoms[backbone_atoms.res_id == res_id]
            coords = []
            for name in backbone_names:
                found = atoms_in_res[atoms_in_res.atom_name == name]
                if len(found) > 0:
                    coords.append(found.coord[0])
                else:
                    coords.append(np.full(3, np.nan))
            backbone_coords.append(coords)
        backbone_coords = np.array(backbone_coords)  # shape: (N_res, 4, 3)

        sample = {
            **msa_features,
            'backbone_coords': backbone_coords,  # shape: (N_res, 4, 3)
            'chain_id': chain_id,
            'aatype': msa_features['target_feat'],
        }
        if self.transform:
            sample = self.transform(sample)
        return sample



import torch
import re
from torch import nn

_restypes = ["A","R","N","D","C", "Q", "E", "G", "H", "I", "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V",]
_restypes_with_x = _restypes + ["X"]
_restypes_with_x_and_gap = _restypes_with_x + ["-"]

restype_order_with_x = {res: i for i, res in enumerate(_restypes_with_x)}
restype_order_with_x_and_gap = {res: i for i, res in enumerate(_restypes_with_x_and_gap)}


def load_a3m_file(file_name: str):
    """Load A3M (multiple sequence alignment) file.
    Input: file_name (path to A3M file)
    Output: list of amino acid sequences from MSA
    """
    with open(file_name, 'r') as f:
        lines = f.readlines()
    description_line_indices = [i for i, l in enumerate(lines) if l.startswith('>')]
    return [lines[i+1].strip() for i in description_line_indices]



def onehot_encode_aa_type(seq, include_gap_token=False):
    """Convert protein sequence to one-hot encoding.
    Input: seq (amino acid sequence), include_gap_token (add gap token)
    Output: (N_res, 21) or (N_res, 22) tensor
    """
    restype_order = restype_order_with_x if not include_gap_token else restype_order_with_x_and_gap
    unknown_idx = restype_order['X']
    sequence_inds = torch.tensor([restype_order.get(a, unknown_idx) for a in seq])
    return nn.functional.one_hot(sequence_inds, num_classes=len(restype_order))



def initial_data_from_seqs(seqs):
    """Process raw MSA sequences to extract initial features.
    Input: seqs (list of amino acid sequences from A3M with lowercase=deletions)
    Output: dict with msa_aatype (N_seq, N_res, 22), msa_deletion_count (N_seq, N_res), aa_distribution (N_res, 22)
    """ 
    unique_seqs = None
    deletion_count_matrix = None
    aa_distribution = None

    deletion_count_matrix = []
    unique_seqs = []
    for seq in seqs:
        deletion_count_list = []
        deletion_counter = 0
        for letter in seq:
            if letter.islower():
                deletion_counter += 1
            else:
                deletion_count_list.append(deletion_counter)
                deletion_counter=0
        seq_without_deletion = re.sub('[a-z]', '', seq)

        if seq_without_deletion in unique_seqs:
            continue

        unique_seqs.append(seq_without_deletion)
        deletion_count_matrix.append(deletion_count_list)
    
    unique_seqs = torch.stack([onehot_encode_aa_type(seq, include_gap_token=True) for seq in unique_seqs], dim=0)
    unique_seqs = unique_seqs.float()
    deletion_count_matrix = torch.tensor(deletion_count_matrix).float()
    aa_distribution = unique_seqs.float().mean(dim=0)

    return { 'msa_aatype': unique_seqs, 'msa_deletion_count': deletion_count_matrix, 'aa_distribution': aa_distribution}

def select_cluster_centers(features, max_msa_clusters=512, seed=None):
    """Select representative cluster centers from MSA.
    Input: features (MSA dict), max_msa_clusters (max cluster count, default 512), seed (optional reproducibility)
    Output: features dict with msa_* containing centers, extra_msa_* containing remainder
    """

    N_seq, N_res = features['msa_aatype'].shape[:2]
    MSA_FEATURE_NAMES = ['msa_aatype', 'msa_deletion_count']
    max_msa_clusters = min(max_msa_clusters, N_seq)

    gen = None
    if seed is not None:
        gen = torch.Generator(features['msa_aatype'].device)
        gen.manual_seed(seed)

    shuffled = torch.randperm(N_seq-1, generator=gen) + 1
    shuffled = torch.cat((torch.tensor([0]), shuffled), dim=0)

    for key in MSA_FEATURE_NAMES:
        extra_key = f'extra_{key}'
        value = features[key]
        features[extra_key] = value[shuffled[max_msa_clusters:]]
        features[key] = value[shuffled[:max_msa_clusters]]

    return features

def mask_cluster_centers(features, mask_probability=0.15, seed=None):
    """Mask cluster center sequences for data augmentation.
    Input: features (MSA dict), mask_probability (masking prob, default 0.15), seed (optional)
    Output: features dict with msa_aatype masked, true_msa_aatype saved
    """

    N_clust, N_res = features['msa_aatype'].shape[:2]
    N_aa_categories = 23 # 20 Amino Acids, Unknown AA, Gap, masked_msa_token
    odds = {
        'uniform_replacement': 0.1,
        'replacement_from_distribution': 0.1,
        'no_replacement': 0.1,
        'masked_out': 0.7,
    }
    gen = None
    if seed is not None:
        gen = torch.Generator(features['msa_aatype'].device)
        gen.manual_seed(seed)
        torch.manual_seed(seed)

    # Save original 22D msa_aatype for no_replacement computation
    original_msa_aatype = features['msa_aatype'].clone()

    # uniform_replacement has shape (22,)
    uniform_replacement = torch.tensor([1/20]*20+[0,0]) * odds['uniform_replacement']
    # replacement_from_distribution has shape (N_res, 22)
    replacement_from_distribution = features['aa_distribution'] * odds['replacement_from_distribution']
    # no_replacement has shape (N_clust, N_res, 22) - using original 22D, not padded
    no_replacement = original_msa_aatype * odds['no_replacement']
    # masked_out has shape (N_clust, N_res, 1)
    masked_out = torch.ones((N_clust, N_res, 1)) * odds['masked_out']

    uniform_replacement = uniform_replacement[None, None, ...].broadcast_to(no_replacement.shape)
    replacement_from_distribution = replacement_from_distribution[None, ...].broadcast_to(no_replacement.shape)

    categories_without_mask_token = uniform_replacement + replacement_from_distribution + no_replacement
    categories_with_mask_token = torch.cat((categories_without_mask_token, masked_out), dim=-1)
    categories_with_mask_token = categories_with_mask_token.reshape(-1, N_aa_categories)
    
    replace_with = torch.distributions.Categorical(categories_with_mask_token).sample()
    replace_with = nn.functional.one_hot(replace_with, num_classes=N_aa_categories)
    replace_with = replace_with.reshape(N_clust, N_res, N_aa_categories)
    replace_with = replace_with.float()

    replace_mask = torch.rand((N_clust, N_res), generator=gen) < mask_probability

    features['true_msa_aatype'] = original_msa_aatype.clone()
    
    aatype_padding = torch.zeros((N_clust, N_res, 1))
    features['msa_aatype'] = torch.cat((original_msa_aatype, aatype_padding), dim=-1)
    
    features['msa_aatype'][replace_mask] = replace_with[replace_mask]

    return features

def cluster_average(feature, extra_feature, cluster_assignment, cluster_assignment_count):
    """Compute average cluster representation via scatter add.
    Input: feature (cluster centers N_clust,N_res,*), extra_feature (extra seqs N_extra,N_res,*), cluster_assignment (cluster idx per extra seq), cluster_assignment_count (count per cluster)
    Output: averaged features (N_clust, N_res, *) by cluster
    """
    N_clust, N_res = feature.shape[:2]
    N_extra = extra_feature.shape[0]

    unsqueezed_extra_shape = (N_extra,) + (1,) * (extra_feature.dim()-1)
    unsqueezed_cluster_shape = (N_clust,) + (1,) * (feature.dim()-1)

    cluster_assignment = cluster_assignment.view(unsqueezed_extra_shape).broadcast_to(extra_feature.shape)
    cluster_sum = torch.scatter_add(feature, dim=0, index=cluster_assignment, src=extra_feature)
    cluster_assignment_count = cluster_assignment_count.view(unsqueezed_cluster_shape).broadcast_to(feature.shape)
    cluster_average = cluster_sum / (cluster_assignment_count + 1)

    return cluster_average



def cluster_assignment(features):
    """Assign extra sequences to closest cluster centers by Hamming distance.
    Input: features (dict with cluster centers and extra sequences already selected)
    Output: features dict with cluster_assignment (indices per extra seq) and cluster_assignment_counts (count per cluster)
    """
    
    N_clust, N_res = features['msa_aatype'].shape[:2]
    N_extra = features['extra_msa_aatype'].shape[0]

    msa_aatype = features['msa_aatype'][...,:21]
    extra_msa_aatype = features['extra_msa_aatype'][...,:21]
    agreement = torch.einsum('cra,era->ce', msa_aatype, extra_msa_aatype)
    assignment = torch.argmax(agreement,dim=0)
    features['cluster_assignment'] = assignment

    assignment_counts = torch.bincount(assignment, minlength=N_clust)
    features['cluster_assignment_counts'] = assignment_counts

    return features

def summarize_clusters(features):
    """Compute cluster summaries via averaging deletion counts and profiles.
    Input: features (dict with cluster centers and extra sequences with assignments)
    Output: features dict with cluster_deletion_mean and cluster_profile for each center
    """

    N_clust, N_res = features['msa_aatype'].shape[:2]
    N_extra = features['extra_msa_aatype'].shape[0]

    cluster_deletion_mean = cluster_average(
        features['msa_deletion_count'],
        features['extra_msa_deletion_count'],
        features['cluster_assignment'],
        features['cluster_assignment_counts'] 
    )

    cluster_deletion_mean = 2/torch.pi * torch.arctan(cluster_deletion_mean/3)
    extra_msa_aatype = features['extra_msa_aatype']
    pad = torch.zeros(extra_msa_aatype.shape[:-1]+(1,), dtype=extra_msa_aatype.dtype, device=extra_msa_aatype.device)
    extra_msa_aatype_padded = torch.cat((extra_msa_aatype, pad), dim=-1)
    
    cluster_profile = cluster_average(
        features['msa_aatype'],
        extra_msa_aatype_padded,
        features['cluster_assignment'],
        features['cluster_assignment_counts']
    )

    features['cluster_deletion_mean'] = cluster_deletion_mean
    features['cluster_profile'] = cluster_profile

    return features

def crop_extra_msa(features, max_extra_msa_count=5120, seed=None):
    """Reduce extra MSA size via random selection.
    Input: features (dict with extra_* keys), max_extra_msa_count (max count, default 5120), seed (optional)
    Output: features dict with extra_* features cropped
    """

    N_extra = features['extra_msa_aatype'].shape[0]
    gen = None
    if seed is not None:
        gen = torch.Generator(features['extra_msa_aatype'].device)
        gen.manual_seed(seed)

    max_extra_msa_count = min(max_extra_msa_count, N_extra)

    inds_to_select = torch.randperm(N_extra, generator=gen)[:max_extra_msa_count]
    for k in features.keys():
        if k.startswith('extra_'):
            features[k] = features[k][inds_to_select]

    return features

def calculate_msa_feat(features):
    """Prepare final MSA feature representation by concatenating cluster info.
    Input: features (dict with cluster centers and deletion/profile statistics)
    Output: msa_feat tensor (N_clust, N_res, 49) concatenated features
    """
    
    N_clust, N_res = features['msa_aatype'].shape[:2]

    cluster_msa = features['msa_aatype']

    cluster_has_deletion = (features['msa_deletion_count'] > 0).float().unsqueeze(-1)

    cluster_deletion_value = 2/torch.pi * torch.arctan(features['msa_deletion_count'] / 3)
    cluster_deletion_value = cluster_deletion_value.unsqueeze(-1)

    cluster_deletion_mean = features['cluster_deletion_mean'].unsqueeze(-1)
    cluster_profile = features['cluster_profile']

    msa_feat = torch.cat((cluster_msa, cluster_has_deletion, cluster_deletion_value, cluster_profile, cluster_deletion_mean), dim=-1)

    return msa_feat

def calculate_extra_msa_feat(features):
    """Prepare final extra MSA feature representation with padding.
    Input: features (dict with extra_msa_aatype and extra_msa_deletion_count)
    Output: extra_msa_feat tensor (N_extra, N_res, 25) concatenated features
    """

    N_extra, N_res = features['extra_msa_aatype'].shape[:2]

    padding = torch.zeros((N_extra, N_res, 1))
    extra_msa = torch.cat((features['extra_msa_aatype'], padding), dim=-1)
    extra_msa_has_deletion = (features['extra_msa_deletion_count'] > 0 ).float().unsqueeze(-1)
    extra_msa_deletion_value = 2/torch.pi * torch.arctan(features['extra_msa_deletion_count']/3)
    extra_msa_deletion_value = extra_msa_deletion_value.unsqueeze(-1)

    extra_msa_feat = torch.cat((extra_msa, extra_msa_has_deletion, extra_msa_deletion_value), dim=-1)

    return extra_msa_feat



def create_features_from_a3m(file_name, seed=None):
    """Orchestrate MSA feature extraction pipeline from A3M file.
    Input: file_name (path to A3M file), seed (optional reproducibility seed)
    Output: dict with msa_feat, extra_msa_feat, target_feat (one-hot target seq), residue_index
    """

    select_clusters_seed = None
    mask_clusters_seed = None
    crop_extra_seed = None
    if seed is not None:
        select_clusters_seed = seed
        mask_clusters_seed = seed+1
        crop_extra_seed = seed+2

    seqs = load_a3m_file(file_name)
    features = initial_data_from_seqs(seqs)

    transforms = [
        lambda x: select_cluster_centers(x, max_msa_clusters=64, seed=select_clusters_seed),
        lambda x: mask_cluster_centers(x, seed=mask_clusters_seed),
        cluster_assignment,
        summarize_clusters,
        lambda x: crop_extra_msa(x, max_extra_msa_count=128, seed=crop_extra_seed)
    ]

    for transform in transforms:
        features = transform(features)

    msa_feat = calculate_msa_feat(features)
    extra_msa_feat = calculate_extra_msa_feat(features)

    target_feat = onehot_encode_aa_type(seqs[0], include_gap_token=False).float()
    residue_index = torch.arange(len(seqs[0]))

    return {
        'msa_feat': msa_feat,
        'extra_msa_feat': extra_msa_feat,
        'target_feat': target_feat,
        'residue_index': residue_index
    }

def apply_column_mask(batch):
    """
    Apply reference-only masking: mask positions only in the reference sequence (seq[0]),
    keeping other sequences visible to provide context.

    Call this after create_features_from_a3m during training and MLM
    evaluation. Do NOT call it for real inference (no masking context).

    msa_feat channel layout (49 total):
        0-22  cluster_msa (23-class one-hot, mask token at index 22)
        23    cluster_has_deletion
        24    cluster_deletion_value
        25-47 cluster_profile
        48    cluster_deletion_mean
    """
    col_mask = batch['msa_feat'][0, :, 22] == 1.0   # (N_res,) masked positions
    if col_mask.sum() == 0:
        return batch
    
    # REFERENCE-ONLY MASKING: Only mask the first sequence (reference), keep others visible
    batch['msa_feat'][0, col_mask, :23] = 0.0        # clear AA channels only for ref seq
    batch['msa_feat'][0, col_mask, 22] = 1.0         # set mask token only for ref seq
    batch['msa_feat'][0, col_mask, 25:48] = 0.0      # zero out cluster_profile only for ref
    
    batch['extra_msa_feat'][:, col_mask, :23] = 0.0  # clear extra MSA AA channels
    batch['extra_msa_feat'][:, col_mask, 22] = 1.0   # set mask token for extra seqs
    
    batch['target_feat'][col_mask] = 0.0              # hide true AA from InputEmbedder
    return batch

    
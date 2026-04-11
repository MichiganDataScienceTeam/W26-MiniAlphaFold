import boto3
import json
import os
from botocore import UNSIGNED
from botocore.config import Config
import zipfile
import fsspec

s3 = boto3.client('s3', config=Config(signature_version=UNSIGNED))
BUCKET = 'openfold'
BASE_DIR = './data'
LOCAL_DIR = os.path.join(BASE_DIR, 'msa_5000')
MMCIF_DIR = os.path.join(BASE_DIR, 'mmcif_5000')
os.makedirs(MMCIF_DIR, exist_ok=True)
METADATA_PATH = 'chain_data_cache.json'
CACHE_KEY = 'data_caches/chain_data_cache.json'

if not os.path.exists(LOCAL_DIR):
    os.makedirs(LOCAL_DIR, exist_ok=True)

if not os.path.exists(METADATA_PATH):
    print(f"Metadata {METADATA_PATH} not found. Downloading from S3...")
    try:
        s3.download_file(BUCKET, CACHE_KEY, 'chain_data_cache.json')
    except Exception as e:
        print(f"Could not download metadata: {e}. Please ensure the file exists on S3.")
        exit()

with open(METADATA_PATH, 'r') as f:
    cache = json.load(f)

pdb_to_chains = {}
for chain_id in cache:
    pdb_id = chain_id.split('_')[0]
    pdb_to_chains.setdefault(pdb_id, []).append(chain_id)

single_chain_pdbs = {pdb_id for pdb_id, chains in pdb_to_chains.items() if len(chains) == 1}

filtered_chains = []
for chain_id, info in cache.items():
    pdb_id = chain_id.split('_')[0]
    sequence = info.get('seq', "")
    length = len(sequence)
    if (
        pdb_id in single_chain_pdbs
        and 50 <= length <= 200
        and info.get('resolution', 99) < 3.0
    ):
        filtered_chains.append(chain_id)

selected_chains = filtered_chains

downloaded_paths = []
current_count = 0

fs = fsspec.filesystem('s3', anon=True)
with fs.open(f's3://{BUCKET}/pdb_mmcif.zip', 'rb') as fzip:
    with zipfile.ZipFile(fzip) as zf:
        all_entries = zf.namelist()
        def find_cif(chain_id):
            pdbid = chain_id.split('_')[0]
            candidates = [f"{chain_id}.cif", f"{pdbid}.cif"]
            for entry in all_entries:
                if os.path.basename(entry) in candidates:
                    return entry
            return None

        skipped_msa = 0
        skipped_mmcif = 0
        idx = 0
        for chain_id in selected_chains:
            if len(downloaded_paths) >= 5000:
                break
            local_path = os.path.normpath(os.path.join(LOCAL_DIR, f"{chain_id}.a3m"))
            found = False
            for hits_type in ["bfd_uniclust_hits.a3m", "uniref90_hits.a3m"]:
                s3_key = f"pdb/{chain_id}/a3m/{hits_type}"
                try:
                    s3.download_file(BUCKET, s3_key, local_path)
                    found = True
                    break
                except Exception:
                    continue
            if not found:
                skipped_msa += 1
                continue
            cif_entry = find_cif(chain_id)
            if not cif_entry:
                skipped_mmcif += 1
                continue
            data = zf.read(cif_entry)
            with open(os.path.join(MMCIF_DIR, f"{chain_id}.cif"), 'wb') as out:
                out.write(data)
            downloaded_paths.append(local_path)
            if len(downloaded_paths) % 100 == 0:
                print(f"Downloaded {len(downloaded_paths)}/5000 paired...")
            idx += 1
        print(f"Skipped {skipped_msa} chains due to missing MSA, {skipped_mmcif} due to missing mmCIF.")


manifest_5k = os.path.join(BASE_DIR, 'train_5000.txt')
with open(manifest_5k, 'w') as f:
    f.write('\n'.join(downloaded_paths))
print(f"\n[!] Created {manifest_5k}")
print(f"\nSuccess! {len(downloaded_paths)} paired A3M/mmCIF files available in {LOCAL_DIR} and {MMCIF_DIR}")
print(f"Manifest created: train_5000.txt")
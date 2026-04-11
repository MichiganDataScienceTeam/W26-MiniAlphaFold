import boto3
import json
import os
from botocore import UNSIGNED
from botocore.config import Config

s3 = boto3.client('s3', config=Config(signature_version=UNSIGNED))
BUCKET = 'openfold'
BASE_DIR = './data'
LOCAL_DIR = os.path.join(BASE_DIR, 'msa_5000')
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

small_chains = []
for chain_id, info in cache.items():
    sequence = info.get('seq', "")
    length = len(sequence)
    
    if 50 <= length <= 150 and info.get('resolution', 99) < 3.0:
        small_chains.append(chain_id)

print(f"Found {len(small_chains)} small proteins. Starting targeted download...")

downloaded_paths = []
current_count = 0

for chain_id in small_chains:
    if current_count >= 5000:
        break

    local_path = os.path.normpath(os.path.join(LOCAL_DIR, f"{chain_id}.a3m"))
    
    if os.path.exists(local_path):
        downloaded_paths.append(local_path)
        current_count += 1
        continue

    found = False
    for hits_type in ["bfd_uniclust_hits.a3m", "uniref90_hits.a3m"]:
        s3_key = f"pdb/{chain_id}/a3m/{hits_type}"
        try:
            s3.download_file(BUCKET, s3_key, local_path)
            found = True
            break
        except Exception:
            continue

    if found:
        downloaded_paths.append(local_path)
        current_count += 1
        
        if current_count == 1000:
            manifest_1k = os.path.join(BASE_DIR, 'train_1000.txt')
            with open(manifest_1k, 'w') as f:
                f.write('\n'.join(downloaded_paths))
            print(f"\n[!] Milestone: 1000 files reached. Created {manifest_1k}")

        if current_count % 100 == 0:
            print(f"Downloaded {current_count}/5000...")

manifest_5k = os.path.join(BASE_DIR, 'train_5000.txt')
with open(manifest_5k, 'w') as f:
    f.write('\n'.join(downloaded_paths))

print(f"\nSuccess! {current_count} A3M files available in {LOCAL_DIR}")
print(f"Manifests created: train_1000.txt, train_5000.txt")
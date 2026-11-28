"""
backfill_embeddings.py — Compute and store buffalo_l embeddings for all
existing processed_images records that have face_embedding = NULL.

Run this ONCE after deploying the embedding storage update to populate
embeddings for all missing person reports submitted before the update.

Usage:
    python KAGGLE_services/backfill_embeddings.py

Requirements:
    - Kaggle server must be running (ngrok URL set in ngrok_urls.py or .env)
    - pip install requests python-dotenv

What it does:
    POST /backfill_embeddings  →  server downloads each processed image,
    computes buffalo_l embedding, stores in processed_images.face_embedding,
    adds to in-memory matrix.

After this runs, /search will find ALL missing persons — including old ones.
"""

import sys
import os
import time
from pathlib import Path

# ── Load server URL ───────────────────────────────────────────────────────────
try:
    from ngrok_urls import KAGGLE_SERVER_URL
except ImportError:
    KAGGLE_SERVER_URL = os.environ.get('KAGGLE_SERVER_URL', '')

if not KAGGLE_SERVER_URL:
    print('ERROR: KAGGLE_SERVER_URL not set.')
    print('Set it in ngrok_urls.py or as an environment variable.')
    sys.exit(1)

import requests

SERVER = KAGGLE_SERVER_URL.rstrip('/')

# ── Step 1: Health check ──────────────────────────────────────────────────────
print(f'\nServer: {SERVER}')
print('Checking server health...')

try:
    resp = requests.get(f'{SERVER}/health', timeout=10)
    resp.raise_for_status()
    data = resp.json()
    print(f'  Status : {data.get("status")}')
    print(f'  Device : {data.get("device")}')
    print(f'  ArcFace: {data.get("models", {}).get("arcface")}')
except Exception as e:
    print(f'  ERROR: Server not reachable — {e}')
    print('  Make sure the Kaggle notebook is running and the URL is correct.')
    sys.exit(1)

# ── Step 2: Check how many records need backfilling ───────────────────────────
print('\nChecking model info...')
try:
    resp = requests.get(f'{SERVER}/model_info', timeout=10)
    info = resp.json()
    indexed = info.get('arcface', {}).get('candidates_indexed', '?')
    print(f'  Currently indexed embeddings: {indexed}')
except Exception as e:
    print(f'  Could not fetch model_info: {e}')

# ── Step 3: Run backfill ──────────────────────────────────────────────────────
print('\nStarting backfill...')
print('(This may take several minutes depending on number of records)')
print('Each record: download image → buffalo_l embedding → store in DB')
print()

start = time.time()

try:
    # Long timeout — could take minutes for many records
    resp = requests.post(f'{SERVER}/backfill_embeddings', timeout=600)
    resp.raise_for_status()
    result = resp.json()
except requests.exceptions.Timeout:
    print('Request timed out after 10 minutes.')
    print('The backfill may still be running on the server.')
    print('Check server logs or call /model_info to see updated count.')
    sys.exit(1)
except Exception as e:
    print(f'ERROR: {e}')
    sys.exit(1)

elapsed = time.time() - start

# ── Step 4: Report results ────────────────────────────────────────────────────
print('=' * 55)
print('  BACKFILL COMPLETE')
print('=' * 55)
print(f'  Processed : {result.get("processed", 0)}  (embeddings computed + stored)')
print(f'  Skipped   : {result.get("skipped",  0)}  (no image URL or no face detected)')
print(f'  Failed    : {result.get("failed",   0)}  (download or processing error)')
print(f'  Total now : {result.get("total_candidates", "?")} embeddings in memory')
print(f'  Time      : {elapsed:.1f}s')
print('=' * 55)

if result.get('failed', 0) > 0:
    print(f'\n  ⚠  {result["failed"]} record(s) failed.')
    print('  These may have corrupt images or no detectable face.')
    print('  Check server logs for details.')

if result.get('processed', 0) == 0 and result.get('skipped', 0) == 0:
    print('\n  ✓ Nothing to backfill — all records already have embeddings.')
else:
    print(f'\n  ✓ Done. /search will now find all {result.get("total_candidates")} missing persons.')

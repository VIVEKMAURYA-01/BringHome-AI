"""
client_api.py — Unified client for the BringHome AI Combined Model Server.

All four models (GFPGAN, SAM, Pix2Pix, ArcFace) are served from ONE Kaggle
notebook via a single ngrok URL defined in ngrok_urls.py.

Endpoints:
    GET  /health          — Server + model status
    GET  /model_info      — Model metadata and accuracy info
    POST /gfp_restore     — GFPGAN: blurry image → enhanced face
    POST /sam_transform   — SAM: face image → age-progressed face
    POST /pix_generate    — Pix2Pix: sketch → realistic face
    POST /match           — ArcFace: query image → top 5 matches

Usage (CLI):
    python client_api.py --health
    python client_api.py --model_info
    python client_api.py --gfpgan  --input face.jpg --output result.jpg
    python client_api.py --sam     --input face.jpg --age 40 --output result.jpg
    python client_api.py --pix2pix --input sketch.png --output result.png
    python client_api.py --ping

Usage (Python API):
    from client_api import BringHomeClient
    client = BringHomeClient()
    result = client.gfp_restore("blurry.jpg")
    result.save("restored.jpg")

Requirements:
    pip install requests pillow
"""

import argparse
import base64
import io
import os
import sys
from pathlib import Path
from typing import List, Dict, Optional

import requests
from PIL import Image

# ── Load server URL from central config ───────────────────────────────────────
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ngrok_urls import KAGGLE_SERVER_URL
except (ImportError, AttributeError):
    KAGGLE_SERVER_URL = os.environ.get('KAGGLE_SERVER_URL', 'put your kaagle server url')

TIMEOUT = 120  # seconds


# ── Helpers ───────────────────────────────────────────────────────────────────

def _file_to_base64(path) -> str:
    """Convert image file path or PIL Image to base64 string."""
    if isinstance(path, Image.Image):
        buf = io.BytesIO()
        path.save(buf, format='JPEG', quality=95)
        return base64.b64encode(buf.getvalue()).decode('utf-8')
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def _b64_to_image(b64_str: str) -> Image.Image:
    """Convert base64 string to PIL Image."""
    return Image.open(io.BytesIO(base64.b64decode(b64_str))).convert('RGB')


def _save(img: Image.Image, output_path: str):
    """Save PIL Image to file, creating parent dirs if needed."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)
    print(f'  Saved → {output_path}')


# ── Main Client Class ─────────────────────────────────────────────────────────

class BringHomeClient:
    """
    Unified client for the BringHome AI Combined Model Server.

    Args:
        server_url (str): The ngrok public URL. Reads from ngrok_urls.py by default.
        timeout (int): Request timeout in seconds. Default 120.
    """

    def __init__(self, server_url: str = KAGGLE_SERVER_URL, timeout: int = TIMEOUT):
        self.url = server_url.rstrip('/')
        self.timeout = timeout

    # ── Health & Info ─────────────────────────────────────────────────────────

    def health(self) -> dict:
        """Check server health and all model statuses."""
        resp = requests.get(f'{self.url}/health', timeout=10)
        resp.raise_for_status()
        return resp.json()

    def model_info(self) -> dict:
        """Get metadata and accuracy info for all models."""
        resp = requests.get(f'{self.url}/model_info', timeout=10)
        resp.raise_for_status()
        return resp.json()

    def ping(self) -> bool:
        """Quick check — returns True if server is reachable."""
        try:
            data = self.health()
            return data.get('status') == 'ok'
        except Exception:
            return False

    # ── GFPGAN ────────────────────────────────────────────────────────────────

    def gfp_restore(self, image_input, weight: float = 0.0) -> Image.Image:
        """
        Restore a blurry/CCTV face image using GFPGAN.

        Args:
            image_input: File path (str/Path) or PIL.Image.
            weight (float): 0.0 = full restoration, 1.0 = keep original. Default 0.0.

        Returns:
            PIL.Image — restored face.
        """
        if isinstance(image_input, Image.Image):
            buf = io.BytesIO()
            image_input.save(buf, format='JPEG', quality=95)
            buf.seek(0)
            files = {'file': ('image.jpg', buf, 'image/jpeg')}
        else:
            f = open(image_input, 'rb')
            files = {'file': (Path(image_input).name, f, 'image/jpeg')}

        resp = requests.post(
            f'{self.url}/gfp_restore',
            files=files,
            data={'weight': weight},
            timeout=self.timeout
        )

        if not isinstance(image_input, Image.Image):
            f.close()

        if resp.status_code != 200:
            raise RuntimeError(f'GFPGAN error {resp.status_code}: {resp.text}')

        data = resp.json()
        if data.get('status') != 'ok':
            raise RuntimeError(f'GFPGAN API error: {data.get("error", "unknown")}')

        result = _b64_to_image(data['image'])
        print(f'[GFPGAN] Done. Output size: {result.size}')
        return result

    # ── SAM ───────────────────────────────────────────────────────────────────

    def sam_transform(self, image_input, target_age: int) -> Image.Image:
        """
        Age-progress a face image using SAM.

        Args:
            image_input: File path (str/Path) or PIL.Image.
            target_age (int): Target age 0–100.

        Returns:
            PIL.Image — age-transformed face (1024x1024).
        """
        assert 0 <= target_age <= 100, 'target_age must be 0–100'

        image_b64 = _file_to_base64(image_input)
        resp = requests.post(
            f'{self.url}/sam_transform',
            json={'image_b64': image_b64, 'target_age': target_age},
            timeout=self.timeout
        )

        if resp.status_code != 200:
            raise RuntimeError(f'SAM error {resp.status_code}: {resp.text}')

        data = resp.json()
        if data.get('status') != 'ok':
            raise RuntimeError(f'SAM API error: {data.get("error", "unknown")}')

        result = _b64_to_image(data['result_b64'])
        print(f'[SAM] Done. Target age: {target_age}. Output size: {result.size}')
        return result

    # ── Pix2Pix ───────────────────────────────────────────────────────────────

    def pix_generate(self, image_input) -> Image.Image:
        """
        Convert a face sketch to a realistic face using Pix2Pix.

        Args:
            image_input: File path (str/Path) or PIL.Image.

        Returns:
            PIL.Image — generated realistic face.
        """
        if isinstance(image_input, Image.Image):
            buf = io.BytesIO()
            image_input.save(buf, format='PNG')
            buf.seek(0)
            files = {'file': ('sketch.png', buf, 'image/png')}
        else:
            f = open(image_input, 'rb')
            files = {'file': (Path(image_input).name, f, 'image/png')}

        resp = requests.post(
            f'{self.url}/pix_generate',
            files=files,
            timeout=self.timeout
        )

        if not isinstance(image_input, Image.Image):
            f.close()

        if resp.status_code != 200:
            raise RuntimeError(f'Pix2Pix error {resp.status_code}: {resp.text}')

        data = resp.json()
        if data.get('status') != 'ok':
            raise RuntimeError(f'Pix2Pix API error: {data.get("error", "unknown")}')

        result = _b64_to_image(data['image'])
        print(f'[Pix2Pix] Done. Output size: {result.size}')
        return result

    # ── ArcFace ───────────────────────────────────────────────────────────────

    def store_embedding(self, processed_image_id: str, processed_image_url: str,
                        missing_person_id: str) -> dict:
        """
        Compute and store the face embedding for a processed missing person image.
        Called after a missing person report is submitted and the processed image
        is uploaded to Supabase. Stores the 512-d embedding in the DB so /search
        reads from DB — server restarts have zero impact on matching.

        Args:
            processed_image_id  : UUID of the processed_images row
            processed_image_url : Public URL of the processed image
            missing_person_id   : UUID of the missing_persons row

        Returns:
            dict with status, embedding_index, total_candidates
        """
        resp = requests.post(
            f'{self.url}/store_embedding',
            json={
                'processed_image_id':  processed_image_id,
                'processed_image_url': processed_image_url,
                'missing_person_id':   missing_person_id,
            },
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(f'store_embedding error {resp.status_code}: {resp.text}')
        data = resp.json()
        if data.get('error'):
            raise RuntimeError(f'store_embedding API error: {data["error"]}')
        print(f'[store_embedding] Done. Total candidates: {data.get("total_candidates")}')
        return data

    def backfill_embeddings(self) -> dict:
        """
        Compute and store embeddings for all completed processed_images that
        don't have an embedding yet. Call once after deploying the embedding
        storage update to backfill old records.

        Returns:
            dict with processed, failed, skipped counts
        """
        resp = requests.post(f'{self.url}/backfill_embeddings', timeout=300)
        if resp.status_code != 200:
            raise RuntimeError(f'backfill_embeddings error {resp.status_code}: {resp.text}')
        data = resp.json()
        print(f'[backfill] processed={data.get("processed")} '
              f'failed={data.get("failed")} skipped={data.get("skipped")}')
        return data

    def match(
        self,
        query_image,
        candidates: List[Dict]
    ) -> List[Dict]:
        """
        Match a found person image against the pre-indexed missing persons DB.

        The server pre-indexes all processed_images from Supabase on startup.
        Just send the query image — no candidate list needed.

        Args:
            query_image: File path (str/Path) or PIL.Image of the found person.
            candidates:  Unused — kept for API compatibility. Server handles indexing.

        Returns:
            List of top 5 matches sorted by distance (ascending):
            [{'id', 'missing_person_id', 'distance', 'photo_url'}, ...]
            Lower distance = better match.
        """
        if isinstance(query_image, Image.Image):
            buf = io.BytesIO()
            query_image.save(buf, format='JPEG', quality=95)
            buf.seek(0)
            files = {'photo': ('query.jpg', buf, 'image/jpeg')}
        else:
            f = open(query_image, 'rb')
            files = {'photo': (Path(query_image).name, f, 'image/jpeg')}

        resp = requests.post(
            f'{self.url}/search',
            files=files,
            timeout=self.timeout
        )

        if not isinstance(query_image, Image.Image):
            f.close()

        if resp.status_code != 200:
            raise RuntimeError(f'ArcFace /search error {resp.status_code}: {resp.text}')

        data = resp.json()
        if data.get('error'):
            raise RuntimeError(f'ArcFace API error: {data["error"]}')

        results = data.get('results', [])
        print(f'[ArcFace] Done. {len(results)} matches returned.')
        return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='BringHome AI — Unified model client'
    )
    parser.add_argument('--url', default=KAGGLE_SERVER_URL, help='Server ngrok URL')

    # Actions
    parser.add_argument('--ping',       action='store_true', help='Ping the server')
    parser.add_argument('--health',     action='store_true', help='Full health check')
    parser.add_argument('--model_info', action='store_true', help='Show model metadata')
    parser.add_argument('--gfpgan',     action='store_true', help='Run GFPGAN restoration')
    parser.add_argument('--sam',        action='store_true', help='Run SAM age transform')
    parser.add_argument('--pix2pix',    action='store_true', help='Run Pix2Pix generation')
    parser.add_argument('--backfill',   action='store_true', help='Backfill embeddings for old records')

    # Shared args
    parser.add_argument('--input',  '-i', help='Input image path')
    parser.add_argument('--output', '-o', help='Output image path')
    parser.add_argument('--weight', type=float, default=0.0, help='GFPGAN weight (default 0.0)')
    parser.add_argument('--age',    type=int,   default=40,  help='SAM target age (default 40)')

    args = parser.parse_args()
    client = BringHomeClient(server_url=args.url)

    # ── Ping ──────────────────────────────────────────────────────────────────
    if args.ping:
        ok = client.ping()
        print(f'Server {"✓ reachable" if ok else "✗ unreachable"}: {args.url}')
        sys.exit(0 if ok else 1)

    # ── Health ────────────────────────────────────────────────────────────────
    if args.health:
        data = client.health()
        print('\n── Health ──────────────────────────────')
        print(f'  Status : {data["status"]}')
        print(f'  Device : {data.get("device", "?")}')
        print(f'  CUDA   : {data.get("cuda", "?")}')
        print('  Models :')
        for model, status in data.get('models', {}).items():
            print(f'    {model:<10} {status}')
        return

    # ── Model Info ────────────────────────────────────────────────────────────
    if args.model_info:
        data = client.model_info()
        print('\n── Model Info ──────────────────────────')
        for model, info in data.items():
            print(f'\n  [{model.upper()}]')
            for k, v in info.items():
                print(f'    {k:<15} {v}')
        return

    # ── GFPGAN ────────────────────────────────────────────────────────────────
    if args.gfpgan:
        if not args.input:
            print('[ERROR] --input required for --gfpgan')
            sys.exit(1)
        output = args.output or f'{Path(args.input).stem}_restored.jpg'
        result = client.gfp_restore(args.input, weight=args.weight)
        _save(result, output)
        return

    # ── SAM ───────────────────────────────────────────────────────────────────
    if args.sam:
        if not args.input:
            print('[ERROR] --input required for --sam')
            sys.exit(1)
        output = args.output or f'{Path(args.input).stem}_age{args.age}.jpg'
        result = client.sam_transform(args.input, target_age=args.age)
        _save(result, output)
        return

    # ── Pix2Pix ───────────────────────────────────────────────────────────────
    if args.pix2pix:
        if not args.input:
            print('[ERROR] --input required for --pix2pix')
            sys.exit(1)
        output = args.output or f'{Path(args.input).stem}_generated.png'
        result = client.pix_generate(args.input)
        _save(result, output)
        return

    # ── Backfill ──────────────────────────────────────────────────────────────
    if args.backfill:
        print('Running backfill_embeddings...')
        result = client.backfill_embeddings()
        print(f'  Processed : {result.get("processed")}')
        print(f'  Skipped   : {result.get("skipped")}')
        print(f'  Failed    : {result.get("failed")}')
        print(f'  Total now : {result.get("total_candidates")}')
        return

    parser.print_help()


if __name__ == '__main__':
    main()

"""
bulk_process.py — Bulk image processing for all three model pipelines.

Reads from:
    kaggle_services_IO/gfp_in/   → processes via GFPGAN  → kaggle_services_IO/gfp_out/
    kaggle_services_IO/sam_in/   → processes via SAM      → kaggle_services_IO/sam_out/
    kaggle_services_IO/pix_in/   → processes via Pix2Pix  → kaggle_services_IO/pix_out/

Usage:
    python KAGGLE_services/bulk_process.py               # run all three
    python KAGGLE_services/bulk_process.py --gfp         # GFPGAN only
    python KAGGLE_services/bulk_process.py --sam         # SAM only
    python KAGGLE_services/bulk_process.py --pix         # Pix2Pix only
    python KAGGLE_services/bulk_process.py --sam --age 50
    python KAGGLE_services/bulk_process.py --skip-existing  # skip already done

Requirements:
    pip install requests pillow tqdm
    Server must be running (ngrok URL set in ngrok_urls.py)
"""

import argparse
import os
import sys
import time
from pathlib import Path

from tqdm import tqdm

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
IO   = ROOT / 'kaggle_services_IO'

GFP_IN  = IO / 'gfp_in'
GFP_OUT = IO / 'gfp_out'
SAM_IN  = IO / 'sam_in'
SAM_OUT = IO / 'sam_out'
PIX_IN  = IO / 'ajit_in'
PIX_OUT = IO / 'ajit_out'

sys.path.insert(0, str(ROOT))

try:
    from ngrok_urls import KAGGLE_SERVER_URL
except ImportError:
    KAGGLE_SERVER_URL = os.environ.get('KAGGLE_SERVER_URL', '            ')

if not KAGGLE_SERVER_URL:
    print('ERROR: KAGGLE_SERVER_URL not set.')
    print('Set it in ngrok_urls.py or as environment variable.')
    sys.exit(1)

from KAGGLE_services.client_api import BringHomeClient

SUPPORTED_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_images(folder: Path) -> list[Path]:
    """Return all image files in folder, sorted numerically by face index."""
    import re
    imgs = [f for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXT]
    def sort_key(p):
        m = re.search(r'\((\d+)\)', p.name)
        return int(m.group(1)) if m else 0
    return sorted(imgs, key=sort_key)


def output_path(out_dir: Path, input_file: Path, suffix: str = '.jpg') -> Path:
    """Build output path: same stem as input, fixed suffix, in out_dir."""
    stem = input_file.stem.strip()   # strip trailing spaces (pix_in has double space)
    return out_dir / f'{stem}{suffix}'


def run_bulk(
    label: str,
    in_dir: Path,
    out_dir: Path,
    process_fn,
    out_ext: str = '.jpg',
    skip_existing: bool = False,
):
    """
    Process all images in in_dir through process_fn, save to out_dir.

    Args:
        label         : display name for progress (e.g. 'GFPGAN')
        in_dir        : input folder
        out_dir       : output folder
        process_fn    : callable(input_path) → PIL.Image
        out_ext       : output file extension
        skip_existing : if True, skip files already in out_dir
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    images = get_images(in_dir)

    if not images:
        print(f'[{label}] No images found in {in_dir}')
        return

    print(f'\n[{label}] {len(images)} images  {in_dir} → {out_dir}')

    done = failed = skipped = 0
    failures = []
    t_start = time.time()

    for img_path in tqdm(images, desc=label, unit='img'):
        out_file = output_path(out_dir, img_path, out_ext)

        if skip_existing and out_file.exists():
            skipped += 1
            continue

        try:
            result = process_fn(str(img_path))
            result.save(str(out_file))
            done += 1
        except Exception as e:
            failed += 1
            failures.append((img_path.name, str(e)))
            tqdm.write(f'  [FAIL] {img_path.name}: {e}')

    elapsed = time.time() - t_start
    print(f'\n[{label}] Done in {elapsed:.1f}s')
    print(f'  ✓ Processed : {done}')
    print(f'  ↷ Skipped   : {skipped}')
    print(f'  ✗ Failed    : {failed}')

    if failures:
        log = out_dir / '_failures.txt'
        with open(log, 'w') as f:
            for name, err in failures:
                f.write(f'{name}\t{err}\n')
        print(f'  Failure log → {log}')

    return done, failed, skipped


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Bulk process face images through GFPGAN / SAM / Pix2Pix'
    )
    parser.add_argument('--gfp',           action='store_true', help='Run GFPGAN on gfp_in → gfp_out')
    parser.add_argument('--sam',           action='store_true', help='Run SAM on sam_in → sam_out')
    parser.add_argument('--pix',           action='store_true', help='Run Pix2Pix on pix_in → pix_out')
    parser.add_argument('--age',           type=int, default=40, help='SAM target age (default: 40)')
    parser.add_argument('--gfp-weight',    type=float, default=0.0,
                        help='GFPGAN weight: 0.0=full restore, 1.0=keep original (default: 0.0)')
    parser.add_argument('--skip-existing', action='store_true',
                        help='Skip images that already have output files')
    parser.add_argument('--url',           default=KAGGLE_SERVER_URL, help='Server ngrok URL')
    parser.add_argument('--file', '-f',    help=(
        'Process a single file instead of the whole folder. '
        'Must be used together with --gfp, --sam, or --pix. '
        'Output is saved to the corresponding *_out folder. '
        'Example: --pix --file "kaggle_services_IO/pix_in/face  (5).jpg"'
    ))
    args = parser.parse_args()

    # Validate --file usage
    if args.file:
        model_flags = [args.gfp, args.sam, args.pix]
        if sum(model_flags) != 1:
            print('ERROR: --file requires exactly one model flag: --gfp, --sam, or --pix')
            sys.exit(1)

    # If no specific model flag (and no --file), run all three
    run_all = not (args.gfp or args.sam or args.pix)

    client = BringHomeClient(server_url=args.url)

    # ── Health check ──────────────────────────────────────────────────────────
    print(f'Server: {args.url}')
    print('Checking server health...')
    try:
        health = client.health()
        print(f'  Status : {health.get("status")}')
        print(f'  Device : {health.get("device", "?")}')
        models = health.get('models', {})
        for m, s in models.items():
            print(f'  {m:<12}: {s}')
        if health.get('status') != 'ok':
            print('ERROR: Server not ready.')
            sys.exit(1)
    except Exception as e:
        print(f'ERROR: Cannot reach server — {e}')
        sys.exit(1)

    summary = {}

    # ── Single file mode ──────────────────────────────────────────────────────
    if args.file:
        input_path = Path(args.file)
        if not input_path.exists():
            print(f'ERROR: File not found: {input_path}')
            sys.exit(1)

        if args.gfp:
            out_dir  = GFP_OUT
            label    = 'GFPGAN'
            process  = lambda p: client.gfp_restore(p, weight=args.gfp_weight)
        elif args.sam:
            out_dir  = SAM_OUT
            label    = f'SAM (age={args.age})'
            process  = lambda p: client.sam_transform(p, target_age=args.age)
        else:  # --pix
            out_dir  = PIX_OUT
            label    = 'Pix2Pix'
            process  = lambda p: client.pix_generate(p)

        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = output_path(out_dir, input_path, '.jpg')

        if args.skip_existing and out_file.exists():
            print(f'[{label}] Skipping (already exists): {out_file}')
            sys.exit(0)

        print(f'[{label}] Processing: {input_path.name}')
        t0 = time.time()
        try:
            result = process(str(input_path))
            result.save(str(out_file))
            print(f'[{label}] Done in {time.time()-t0:.1f}s  → {out_file}')
        except Exception as e:
            print(f'[{label}] FAILED: {e}')
            sys.exit(1)
        sys.exit(0)

    # ── GFPGAN ────────────────────────────────────────────────────────────────
    if run_all or args.gfp:
        result = run_bulk(
            label         = 'GFPGAN',
            in_dir        = GFP_IN,
            out_dir       = GFP_OUT,
            process_fn    = lambda p: client.gfp_restore(p, weight=args.gfp_weight),
            out_ext       = '.jpg',
            skip_existing = args.skip_existing,
        )
        summary['GFPGAN'] = result

    # ── SAM ───────────────────────────────────────────────────────────────────
    if run_all or args.sam:
        print(f'\n[SAM] Target age: {args.age}')
        result = run_bulk(
            label         = 'SAM',
            in_dir        = SAM_IN,
            out_dir       = SAM_OUT,
            process_fn    = lambda p: client.sam_transform(p, target_age=args.age),
            out_ext       = '.jpg',
            skip_existing = args.skip_existing,
        )
        summary['SAM'] = result

    # ── Pix2Pix ───────────────────────────────────────────────────────────────
    if run_all or args.pix:
        result = run_bulk(
            label         = 'Pix2Pix',
            in_dir        = PIX_IN,
            out_dir       = PIX_OUT,
            process_fn    = lambda p: client.pix_generate(p),
            out_ext       = '.jpg',
            skip_existing = args.skip_existing,
        )
        summary['Pix2Pix'] = result

    # ── Final summary ─────────────────────────────────────────────────────────
    print('\n' + '=' * 55)
    print('  BULK PROCESSING COMPLETE')
    print('=' * 55)
    print(f'  {"Model":<12} {"Done":>6}  {"Failed":>6}  {"Skipped":>8}')
    print(f'  {"-"*12}  {"-"*6}  {"-"*6}  {"-"*8}')
    for model, res in summary.items():
        if res:
            d, f, s = res
            print(f'  {model:<12} {d:>6}  {f:>6}  {s:>8}')
    print('=' * 55)
    print(f'\n  Output folders:')
    print(f'    GFPGAN  → {GFP_OUT}')
    print(f'    SAM     → {SAM_OUT}')
    print(f'    Pix2Pix → {PIX_OUT}')


if __name__ == '__main__':
    main()

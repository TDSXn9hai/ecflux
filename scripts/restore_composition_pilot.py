"""Restore the archived pilot input manifests from pinned Pexels records and generated 9B images."""

import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

from composition_pilot_data import rows, write_rows
from rebuild_pexels import read_payload

CODE = Path(__file__).resolve().parents[1]
ARCHIVE = CODE / 'docs/experiments/2026-12-11-composition/pilot'


def compressed_rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def setup_pexels(raw_dir, out):
    spec = importlib.util.spec_from_file_location('pexels_format', CODE / 'data/prepare_pexels_aes.py')
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    for name in ('train_A', 'hps_holdout'):
        source = compressed_rows(ARCHIVE / f'data/{name}.sources.jsonl.gz')
        # Access each TFRecord in offset order while retaining the original training slot order.
        restored = [None] * len(source)
        for i in sorted(range(len(source)), key=lambda i: (source[i]['shard'], source[i]['offset'])):
            record = source[i]
            image = out / 'pexels' / record['image']
            data = parser.parse_example(read_payload(raw_dir / record['shard'], record['offset']))
            png = data['image'][0]
            if hashlib.sha256(png).hexdigest() != record['image_sha256']:
                raise ValueError(f"Pexels record differs in {record['shard']} at offset {record['offset']}")
            captions = [text.decode('utf-8', 'replace') for text in data['caption']]
            caption = min((' '.join(text.split()) for text in captions if text.strip()), key=len)
            image.parent.mkdir(parents=True, exist_ok=True)
            if image.is_file():
                if image.read_bytes() != png:
                    raise ValueError(f'Existing image differs at {image}')
            else:
                temporary = image.with_suffix('.tmp')
                temporary.write_bytes(png)
                temporary.replace(image)
            restored[i] = {'image': str(image), 'caption': caption, 'image_sha256': record['image_sha256']}
        write_rows(out / 'data' / f'{name}.jsonl', restored)


def setup_pairs(out, images, strict):
    pair_slots = compressed_rows(ARCHIVE / 'data/paired_slots.jsonl.gz')
    candidate_path = ARCHIVE / 'teachers/full/9B/candidates.jsonl.gz'
    candidates = {r['id']: r for r in compressed_rows(candidate_path)}
    expected = json.loads((ARCHIVE / 'data/synthetic_image_sha256.json').read_bytes())
    for image_id, digest in expected.items():
        filename = images / (image_id + '.png')
        if not filename.is_file():
            raise FileNotFoundError(filename)
        if strict and hashlib.sha256(filename.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Image bytes differ at {filename}')
    base = rows(out / 'data/train_A.jsonl')
    for group, candidate_key in (('B', 'first'), ('C', 'verified')):
        result = base.copy()
        for pair in pair_slots:
            row = candidates[pair[candidate_key]]
            result[pair['slot']] = {'image': str(images / (row['id'] + '.png')),
                                    'caption': row['prompt'], 'synthetic_id': row['id']}
        write_rows(out / 'data' / f'train_{group}.jsonl', result)
    write_rows(out / 'data/paired_slots.jsonl', pair_slots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='fresh experiment output directory')
    parser.add_argument('--pexels-shards', type=Path, help='directory of pinned i1-datasets TFRecords')
    parser.add_argument('--synthetic-images', type=Path, help='directory of generated PNGs named by candidate ID')
    parser.add_argument('--check-original-synthetic-bytes', action='store_true')
    args = parser.parse_args()
    if args.pexels_shards is None and args.synthetic_images is None:
        parser.error('supply --pexels-shards, --synthetic-images, or both')
    out = args.out.resolve()
    (out / 'data').mkdir(parents=True, exist_ok=True)
    if args.pexels_shards is not None:
        setup_pexels(args.pexels_shards, out)
        shutil.copytree(ARCHIVE / 'prompts', out / 'prompts', dirs_exist_ok=True)
    if args.synthetic_images is not None:
        setup_pairs(out, args.synthetic_images.resolve(), args.check_original_synthetic_bytes)


if __name__ == '__main__':
    main()

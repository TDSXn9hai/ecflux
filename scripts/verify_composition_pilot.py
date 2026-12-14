"""Verify the frozen composition pilot budgets, data pairing and completed evaluations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from composition_pilot_data import rows
from run_composition_pilot import GEN_SEEDS, TRAIN_SEEDS
from train_composition_pilot import hash_file


def read(path):
    return json.loads(path.read_text())


def check(root):
    data = root / 'data'
    a, b, c = [rows(data / f'train_{group}.jsonl') for group in 'ABC']
    pairs = {row['slot']: row for row in rows(data / 'paired_slots.jsonl')}
    assert len(a) == len(b) == len(c) == 800 * 64
    assert set(pairs) == set(range(4, len(a), 5))
    for index, (base, first, accepted) in enumerate(zip(a, b, c)):
        if index in pairs:
            assert first['caption'] == accepted['caption']
            assert first['synthetic_id'] == pairs[index]['first'] and accepted['synthetic_id'] == pairs[index]['verified']
        else:
            assert base == first == accepted
    assert not {r['image_sha256'] for r in a} & {r['image_sha256'] for r in rows(data / 'hps_holdout.jsonl')}
    manifest = read(root / 'prompts/manifest.json')
    for name, digest in manifest['files'].items():
        assert hash_file(root / 'prompts' / name) == digest
    chosen = read(root / 'teacher_selection.json')['teacher']
    teacher = root / 'teachers/full' / chosen
    candidates = {r['id']: r for r in rows(teacher / 'candidates.jsonl')}
    scores = {r['id']: r['correct'] for r in read(teacher / 'scores.json')['results']}
    assert len(candidates) == len(scores) == 4000
    for row in pairs.values():
        first, accepted = candidates[row['first']], candidates[row['verified']]
        assert first['prompt_id'] == accepted['prompt_id'] == row['prompt_id'] and first['draw'] == 0
        assert scores[accepted['id']] is True
        assert not any(scores[f"{row['prompt_id']}-d{draw}"] for draw in range(accepted['draw']))
    result = {'status': 'verified', 'training_samples_per_run': len(a), 'synthetic_slots': len(pairs),
              'category_exposures': dict(Counter(r['category'] for r in pairs.values())), 'runs': {}}
    for group in ('A', 'B', 'C', 'V'):
        for seed in TRAIN_SEEDS:
            key = f'{group}/{seed}'
            run = root / 'runs' / group / f'seed_{seed}'
            records = rows(run / 'training/train_metrics.jsonl')
            assert [r['step'] for r in records] == list(range(0, 800, 10)) + [799], key
            assert all(r['optimizer'] == 'AdamW8bit' for r in records), key
            assert all(r['w_gt'] == (group != 'V') and r['w_vel'] == (group == 'V') and
                       r['w_hid'] == r['w_attn'] == 0 for r in records), key
            receipt = read(run / 'completed.json')
            assert receipt['steps'] == 800 and receipt['sha256'] == hash_file(run / 'training/final/model.safetensors'), key
            identity = read(run / 'training_inputs.json')
            assert identity['data_sha256'] == hash_file(data / f"train_{group if group != 'V' else 'A'}.jsonl"), key
            for generated in GEN_SEEDS:
                directory = run / 'evaluation' / f'seed_{generated}'
                protocol = read(directory / 'quality_manifest.json')
                quality = read(directory / 'quality.json')
                assert protocol['checkpoint_sha256'] == receipt['sha256'] and quality['seed'] == generated, key
                assert quality['protocol_sha256'] == hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest(), key
            result['runs'][key] = receipt
    assert read(root / 'summary.json')['status'] == 'complete'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    result = check(args.root)
    (args.root / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

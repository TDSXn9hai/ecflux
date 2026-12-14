"""Freeze Pexels slots and matched first-draw / verified image indices for the pilot."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def write_rows(path, data):
    content = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in data)
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f'Frozen index differs: {path}')
    else:
        temporary = path.with_suffix('.tmp')
        temporary.write_text(content)
        temporary.replace(path)


def base_data(source, out, steps, batch_size, hps_count):
    total = steps * batch_size
    if total % 5:
        raise ValueError('Pilot needs an integer number of 20% synthetic slots')
    rng = random.Random(68049)
    with source.open() as stream:
        selected = rng.sample(range(sum(1 for _ in stream)), total + hps_count)
        order = {index: position for position, index in enumerate(selected)}
    ordered = [None] * len(order)
    with source.open() as stream:
        for index, line in enumerate(stream):
            if index in order:
                row = json.loads(line)
                image = Path(row['image'])
                if not image.is_absolute():
                    image = source.parent / image
                ordered[order[index]] = {'image': str(image.resolve()), 'caption': row['caption'],
                                         'image_sha256': row['image_sha256']}
    if len({r['image_sha256'] for r in ordered}) != len(ordered):
        raise ValueError('Pexels train and HPS holdout contain duplicate image content')
    if not all(Path(r['image']).is_file() for r in ordered):
        raise FileNotFoundError('Missing Pexels images')
    write_rows(out / 'train_A.jsonl', ordered[:total])
    write_rows(out / 'hps_holdout.jsonl', ordered[total:])


def build_pairs(prompts, candidates, scores, base, out, teacher):
    prompt_by_id = {row['id']: row for row in prompts}
    index = {row['id']: row for row in candidates}
    judged = {row['id']: row['correct'] for row in scores}
    if len(index) != len(candidates) or len(judged) != len(scores) or index.keys() != judged.keys():
        raise ValueError('Candidate and score IDs must match one-to-one')
    accepted = {}
    totals = Counter(row['category'] for row in prompts)
    first_pass = Counter()
    draws_by_prompt = Counter()
    for row in sorted(candidates, key=lambda row: (row['prompt_id'], row['draw'])):
        parent = row['prompt_id']
        prompt = prompt_by_id[parent]
        if row['prompt'] != prompt['prompt'] or not Path(row['image']).is_file():
            raise ValueError('Candidate prompt or file mismatch')
        if row['draw'] != draws_by_prompt[parent] or type(judged[row['id']]) is not bool:
            raise ValueError('Invalid candidate draw or score')
        draws_by_prompt[parent] += 1
        if row['draw'] == 0 and judged[row['id']]:
            first_pass[prompt['category']] += 1
        if judged[row['id']]:
            accepted.setdefault(parent, row)
    if dict(draws_by_prompt) != dict.fromkeys(prompt_by_id, 4):
        raise ValueError('Expected exactly four draws for each prompt')
    by_category = {category: sorted(k for k in accepted if prompt_by_id[k]['category'] == category)
                   for category in sorted(totals)}
    cutoff = min(map(len, by_category.values()))
    if cutoff < 40:
        raise ValueError(f'Insufficient verified targets, only {cutoff} in least represented category')
    rng = random.Random(8215)
    used = [key for group in by_category.values() for key in rng.sample(group, cutoff)]
    rng.shuffle(used)
    first = {row['prompt_id']: row for row in candidates if row['draw'] == 0}
    first_rows, verified_rows, pairs = list(base), list(base), []
    for group_index, position in enumerate(range(4, len(base), 5)):
        key = used[group_index % len(used)]
        if group_index % len(used) == 0 and group_index:
            rng.shuffle(used)
            key = used[0]
        for dataset, sample in ((first_rows, first[key]), (verified_rows, accepted[key])):
            dataset[position] = {'image': sample['image'], 'caption': sample['prompt'], 'synthetic_id': sample['id']}
        pairs.append({'slot': position, 'prompt_id': key, 'category': prompt_by_id[key]['category'],
                      'first': first[key]['id'], 'verified': accepted[key]['id']})
    write_rows(out / 'train_B.jsonl', first_rows)
    write_rows(out / 'train_C.jsonl', verified_rows)
    write_rows(out / 'paired_slots.jsonl', pairs)
    result = {'teacher': teacher, 'total_prompts': dict(totals), 'first_correct': dict(first_pass),
              'verified_prompts': {cat: len(keys) for cat, keys in by_category.items()},
              'per_category_used': cutoff, 'synthetic_slots': len(pairs),
              'different_slots': sum(row['first'] != row['verified'] for row in pairs),
              'different_unique_prompts': sum(first[key]['id'] != accepted[key]['id'] for key in used),
              'unique_prompt_count': len(used)}
    (out / 'training_mix.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pexels-source', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=800)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--hps-count', type=int, default=200)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base_data(args.pexels_source, args.out, args.steps, args.batch_size, args.hps_count)
    for path in (args.out / 'train_A.jsonl', args.out / 'hps_holdout.jsonl'):
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()

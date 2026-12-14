"""Generate fixed-seed candidates and score them with the local composition evaluator."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from composition_pilot_data import rows, write_rows
from train_composition_pilot import hash_file, write_atomic

CODE = Path(__file__).resolve().parents[1]
TEACHERS = ('4B', '9B', 'Imago-4B')
DRAW_SEEDS = (61911, 61912, 61913, 61914)


def run(repo, model, prompts_file, out, eval_python, draws):
    prompts = rows(prompts_file)
    pipeline = repo / ('weights/FLUX.2-klein-base-9B' if model == '9B' else 'weights/FLUX.2-klein-base-4B')
    transformer = repo / 'weights/Imago-4B' if model == 'Imago-4B' else pipeline
    runtime = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='2')
    out.mkdir(parents=True, exist_ok=True)
    candidate_path = out / 'candidates.jsonl'
    score_path = out / 'scores.json'
    identity = {'model': model, 'pipeline': str(pipeline), 'transformer': str(transformer),
                'prompt_sha256': hash_file(prompts_file), 'draw_seeds': list(DRAW_SEEDS[:draws]),
                'resolution': 512, 'steps': 20, 'cfg': 4.0}
    manifest = out / 'candidate_protocol.json'
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError('Candidate protocol changed')
    if not manifest.exists():
        write_atomic(manifest, json.dumps(identity, indent=2) + '\n')
    if not candidate_path.is_file():
        generate(pipeline, transformer, prompts, out, draws)
    candidates = rows(candidate_path)
    if len(candidates) != len(prompts) * draws:
        raise ValueError('Incomplete candidate index')
    original = {r['id']: r for r in prompts}
    meta_file = out / 'candidate_prompts.jsonl'
    write_rows(meta_file, [{**original[r['prompt_id']], 'id': r['id']} for r in candidates])
    if not score_path.is_file():
        pending_scores = out / 'scores.pending.json'
        pending_scores.unlink(missing_ok=True)
        with (out / 'evaluate.log').open('a') as log:
            subprocess.run([str(eval_python), 'scripts/task1_composition.py', '--repo-root', str(repo),
                            '--prompts', str(meta_file), '--image-index', str(candidate_path), '--out', str(pending_scores),
                            '--counting-policy', 'target_only_v2'], cwd=CODE, env=runtime, check=True,
                           stdout=log, stderr=log)
        pending_scores.replace(score_path)
    scored = json.loads(score_path.read_text())
    if scored['provenance']['image_index_sha256'] != hash_file(candidate_path):
        raise ValueError('Score index fingerprint mismatch')
    positives = {r['id'] for r in scored['results'] if r['correct']}
    passing = {r['prompt_id'] for r in candidates if r['id'] in positives}
    first = {r['prompt_id'] for r in candidates if r['draw'] == 0 and r['id'] in positives}
    counts = Counter(r['category'] for r in prompts)
    summary = {cat: {'prompts': count, 'first': sum(original[x]['category'] == cat for x in first),
                     'any': sum(original[x]['category'] == cat for x in passing)} for cat, count in sorted(counts.items())}
    write_atomic(out / 'coverage.json', json.dumps(summary, indent=2) + '\n')
    print(model, summary, flush=True)


def generate(pipeline, transformer, prompts, out, draws):
    # Run only inference in a child so all model memory is released before evaluation.
    input_file = out / 'generation_inputs.jsonl'
    write_rows(input_file, prompts)
    with (out / 'generate.log').open('a') as log:
        subprocess.run([sys.executable, str(Path(__file__)), '--generate-only', '--pipeline', str(pipeline),
                        '--transformer', str(transformer), '--prompts', str(input_file), '--out', str(out),
                        '--draws', str(draws)], check=True, stdout=log, stderr=log)


def generate_images(pipeline, transformer, prompts_file, out, draws):
    import torch
    sys.path.insert(0, str(CODE))
    from ecflux.generation import T2IGenerator

    prompts = rows(prompts_file)
    images = out / 'images'
    images.mkdir(exist_ok=True)
    runtime = T2IGenerator(str(pipeline), str(transformer), dtype=torch.bfloat16)
    results = []
    started = time.perf_counter()
    for position, row in enumerate(prompts):
        pending = []
        for draw, seed in enumerate(DRAW_SEEDS[:draws]):
            key = f'{row["id"]}-d{draw}'
            image = images / (key + '.png')
            if not image.is_file():
                pending.append((seed, image))
            results.append({'id': key, 'image': str(image.resolve()), 'prompt': row['prompt'],
                            'prompt_id': row['id'], 'category': row['category'], 'draw': draw, 'seed': seed})
        if pending:
            embedding = runtime.text_encoder.encode([row['prompt']])
            for seed, image in pending:
                result = runtime([row['prompt']], height=512, width=512, steps=20, guidance_scale=4.0,
                                 seed=seed, prompt_embeds=embedding)[0]
                temporary = image.with_suffix('.tmp.png')
                result.save(temporary)
                temporary.replace(image)
        if position % 16 == 0 or position + 1 == len(prompts):
            print(f'generated {position + 1}/{len(prompts)} prompts x {draws}, elapsed={time.perf_counter()-started:.1f}', flush=True)
    write_rows(out / 'candidates.jsonl', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path)
    parser.add_argument('--model', choices=TEACHERS)
    parser.add_argument('--eval-python', type=Path)
    parser.add_argument('--prompts', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--draws', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--generate-only', action='store_true')
    parser.add_argument('--pipeline', type=Path)
    parser.add_argument('--transformer', type=Path)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='2')
    if args.generate_only:
        generate_images(args.pipeline, args.transformer, args.prompts, args.out, args.draws)
    else:
        if not all((args.repo_root, args.model, args.eval_python)):
            parser.error('--repo-root, --model, and --eval-python are required for generation and scoring')
        run(args.repo_root, args.model, args.prompts, args.out, args.eval_python, args.draws)


if __name__ == '__main__':
    main()

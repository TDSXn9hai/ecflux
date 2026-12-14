"""Orchestrate the frozen 800-update composition pilot on one of two caller-assigned GPU lanes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from composition_pilot_data import build_pairs, rows, write_rows

CODE = Path(__file__).resolve().parents[1]
TRAIN_SEEDS = (451, 452)
GEN_SEEDS = (29101, 29102)
TRAIN_END = '2026-12-13T13:00:00Z'
EVAL_END = '2026-12-14T00:00:00Z'
EVAL_PYTHON = CODE / '.venv-task1-eval/bin/python'
TEACHERS = ('4B', '9B', 'Imago-4B')


def load(path):
    return json.loads(path.read_text())


def atomic(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2) + '\n')
    tmp.replace(path)


def invoke(out, log, script, *args):
    print(f'launch {script} [{log}]', flush=True)
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='2')
    target = out / log
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('a') as stream:
        subprocess.run([sys.executable, f'scripts/{script}', *map(str, args)], cwd=CODE, env=env,
                       stdout=stream, stderr=stream, check=True)
    print(f'complete {script} [{log}]', flush=True)


def wait_for(path, max_hours):
    end = time.monotonic() + 3600 * max_hours
    while not path.is_file():
        if time.monotonic() >= end:
            raise TimeoutError(f'Waiting for {path}')
        time.sleep(30)


def teacher_pool(repo, out, train_prompts):
    training = rows(train_prompts)
    names = sorted({r['category'] for r in training})
    selection = []
    for name in names:
        pool = sorted((r for r in training if r['category'] == name),
                      key=lambda r: hashlib.sha256(('teacher-pilot:' + r['id']).encode()).digest())
        selection.extend(pool[:32])
    pilot_manifest = out / 'data' / 'teacher_pilot_prompts.jsonl'
    write_rows(pilot_manifest, selection)
    hset = out / 'data' / 'hps_holdout.jsonl'
    prompt_file = out / 'data' / 'train_A.jsonl'
    if not hset.is_file() or not prompt_file.is_file():
        raise FileNotFoundError('Missing the frozen Pexels data')
    winner_path = out / 'teacher_selection.json'
    if not winner_path.is_file():
        available = ['4B', '9B']
        for name in available.copy():
            candidates(repo, out, name, pilot_manifest, 'pilot')
        imago = repo / 'weights/Imago-4B/transformer/diffusion_pytorch_model.safetensors'
        try:
            wait_for(imago, .5)
        except TimeoutError:
            print('Imago weight unavailable at teacher pilot cutoff', flush=True)
        else:
            candidates(repo, out, 'Imago-4B', pilot_manifest, 'pilot')
            available.append('Imago-4B')
        report = {name: load(out / 'teachers' / 'pilot' / name / 'coverage.json') for name in available}
        def key(name):
            scores = report[name].values()
            return (statistics.mean(r['any'] / r['prompts'] for r in scores),
                    statistics.mean(r['first'] / r['prompts'] for r in scores), -TEACHERS.index(name))
        winner = max(available, key=key)
        atomic(winner_path, {'teacher': winner, 'available': available, 'pilot_coverage': report,
                            'rule': 'Largest macro pass@4, then macro pass@1; fixed model order if tied.',
                            'protocol': '32 prompts per category, same four candidate seeds, 512px 20 steps CFG 4.'})
    winner = load(winner_path)['teacher']
    print(f'Selected training-side teacher: {winner}', flush=True)
    candidates(repo, out, winner, train_prompts, 'full')
    teacher_output = out / 'teachers' / 'full' / winner
    build_pairs(training, rows(teacher_output / 'candidates.jsonl'), load(teacher_output / 'scores.json')['results'],
                rows(prompt_file), out / 'data', winner)
    atomic(out / 'data' / 'training_mix_ready.json', load(out / 'data' / 'training_mix.json'))


def candidates(repo, out, model, prompts, phase):
    invoke(out, f'teachers/{phase}/{model}.log', 'composition_pilot_candidates.py', '--repo-root', repo,
           '--model', model, '--eval-python', EVAL_PYTHON, '--prompts', prompts,
           '--out', out / 'teachers' / phase / model, '--draws', 4)


def train(repo, out, group, seed):
    run = f'runs/{group}/seed_{seed}'
    invoke(out, f'{run}/driver_train.log', 'train_composition_pilot.py', '--repo-root', repo, '--out', out,
           '--group', group, '--seed', seed, '--deadline', TRAIN_END)


def evaluate(repo, out, holdout, model, dest):
    env = dict(os.environ, HPSV2_CHECKPOINT=str(repo / 'weights/hpsv2/HPS_v2.1_compressed.pt'),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='2')
    for seed in GEN_SEEDS:
        if (dest / f'seed_{seed}/quality.json').is_file():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / 'driver_eval.log').open('a') as log:
            subprocess.run([sys.executable, 'scripts/task1_quality.py', '--pipeline',
                            str(repo / 'weights/FLUX.2-klein-base-4B'), '--student', str(model),
                            '--pexels', str(out / 'data/hps_holdout.jsonl'), '--composition', str(holdout),
                            '--out', str(dest / f'seed_{seed}'), '--repo-root', str(repo), '--eval-python',
                            str(EVAL_PYTHON), '--seed', str(seed), '--deadline', EVAL_END,
                            '--counting-policy', 'target_only_v2'], cwd=CODE, env=env, check=True, stdout=log, stderr=log)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--train-prompts', type=Path, required=True)
    p.add_argument('--holdout', type=Path, required=True)
    p.add_argument('--lane', choices=('3', '4'), required=True)
    a = p.parse_args()
    repo, out = a.repo_root.resolve(), a.out.resolve()
    holdout = a.holdout.resolve()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != a.lane:
        raise ValueError('GPU lane must match CUDA_VISIBLE_DEVICES')
    if not holdout.is_file() or not a.train_prompts.is_file():
        raise FileNotFoundError('Frozen composition prompt manifests not found')
    seed = TRAIN_SEEDS[int(a.lane) - 3]
    if a.lane == '4':
        teacher_pool(repo, out, a.train_prompts.resolve())
    groups = ('A', 'V', 'B', 'C') if a.lane == '3' else ('A', 'B', 'C', 'V')
    for group in groups:
        if group in ('B', 'C'):
            wait_for(out / 'data/training_mix_ready.json', 14)
        train(repo, out, group, seed)
        run = out / 'runs' / group / f'seed_{seed}'
        evaluate(repo, out, holdout, run / 'training/final', run / 'evaluation')
    baseline = ('stage5_main_pruned' if a.lane == '3' else 'stage5_main_long')
    evaluate(repo, out, holdout, repo / 'weights/hf_models/ecflux' / baseline, out / 'baselines' / baseline)
    atomic(out / f'lane_{a.lane}_complete.json', {'seed': seed, 'groups': ['A', 'B', 'C', 'V'], 'baseline': baseline})


if __name__ == '__main__':
    main()

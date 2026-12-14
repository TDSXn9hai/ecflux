"""Run a frozen EC-FLUX pilot training arm on the one CUDA device assigned by the caller."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import time_ns

import yaml

CODE = Path(__file__).resolve().parents[1]


def hash_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hash_stream(stream)


def hash_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(8 << 20), b''):
        digest.update(block)
    return digest.hexdigest()


def write_atomic(path, text):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def read_metrics(path, before):
    if not path.is_file():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        if row['step'] >= before:
            break
        records.append(row)
    return records


def at_expected_steps(records, completed, total):
    steps = list(range(0, completed, 10))
    if completed == total and (total - 1) % 10:
        steps.append(total - 1)
    return [row['step'] for row in records] == steps and all(row['optimizer'] == 'AdamW8bit' for row in records)


def complete_export(directory, student, cfg):
    from safetensors import safe_open
    import torch

    spec = json.loads((directory / 'prune_spec.json').read_text())
    expected = json.loads((student / 'prune_spec.json').read_text())
    if any(spec[key] != expected[key] for key in ('base_config', 'double', 'single')):
        return False
    saved = spec['extra']['distill']
    if any(saved[key] != value for key, value in cfg['distill'].items()):
        return False
    with safe_open(student / 'model.safetensors', framework='pt', device='cpu') as base, \
         safe_open(directory / 'model.safetensors', framework='pt', device='cpu') as final:
        if base.keys() != final.keys() or any(
            base.get_slice(key).get_shape() != final.get_slice(key).get_shape() for key in base.keys()
        ):
            return False
    torch.load(directory / 'projectors.pt', map_location='meta', weights_only=True)
    return True


def reconcile_resume(training, steps):
    import torch

    metrics = training / 'train_metrics.jsonl'
    if not metrics.is_file():
        return
    state = training / 'resume/state.pt'
    completed = torch.load(state, map_location='meta', weights_only=False)['step'] if state.is_file() else 0
    records = read_metrics(metrics, completed)
    if not 0 <= completed < steps or not at_expected_steps(records, completed, steps):
        raise ValueError('Metric prefix differs from the resume update budget')
    write_atomic(metrics, ''.join(json.dumps(row) + '\n' for row in records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--group', choices=('A', 'B', 'C', 'V'), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, default=800)
    parser.add_argument('--deadline', required=True)
    args = parser.parse_args()
    out, repo = args.out.resolve(), args.repo_root.resolve()
    group = args.group
    root = out / 'runs' / group / f'seed_{args.seed}'
    training = root / 'training'
    data = out / 'data' / f'train_{group if group != "V" else "A"}.jsonl'
    if not data.is_file():
        raise FileNotFoundError(data)
    if len(data.read_text().splitlines()) != args.steps * 64:
        raise ValueError('Frozen dataset length must equal the number of training slots')
    pipe = repo / 'weights/FLUX.2-klein-base-4B'
    student = repo / 'weights/hf_models/ecflux/stage5_main_pruned'
    cfg = {'_base_': str(CODE / 'configs/distill.yaml'), 'seed': args.seed, 'student': str(student),
           'paths': {'student_pipeline': str(pipe), 'teacher_pipeline': str(pipe)},
           'teacher': {'mode': 'online' if group == 'V' else 'gt', 'embeds_key': 'prompt_embeds', 'strict_embeds': True},
           'data': {'mode': 'online', 'sources': [str(data)], 'resolution': 512, 'max_sequence_length': 512},
           'distill': {'use_vel': group == 'V', 'use_hid': False, 'use_attn': False, 'lambda_vel': float(group == 'V'),
                       'lambda_gt': float(group != 'V'), 'lambda_hid': 0., 'lambda_attn': 0., 'robust': False,
                       'freeze_projectors': True},
           'train': {'global_batch_size': 64, 'micro_batch_size': 4, 'max_steps': args.steps, 'warmup_steps': 80,
                     'save_every': 200, 'log_every': 10, 'num_workers': 0, 'deterministic_plan': True,
                     'require_fresh': False, 'deadline_utc': args.deadline, 'use_8bit_adam': True},
           'wandb': {'enabled': False}}
    meta = {'data_sha256': hash_file(data), 'student_sha256': hash_file(student / 'model.safetensors'),
            'spec_sha256': hash_file(student / 'prune_spec.json'),
            'config': cfg}
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / 'training_inputs.json'
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError('Run input identity changed')
    if not manifest.exists():
        write_atomic(manifest, json.dumps(meta, indent=2) + '\n')
    cfg_path = root / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg))
    done = root / 'completed.json'
    final = training / 'final/model.safetensors'
    if done.exists():
        if json.loads(done.read_text())['sha256'] != hash_file(final):
            raise ValueError('Existing final checkpoint differs')
        return
    records = read_metrics(training / 'train_metrics.jsonl', args.steps)
    recovered = False
    if final.parent.exists():
        if at_expected_steps(records, args.steps, args.steps):
            try:
                recovered = complete_export(final.parent, student, cfg)
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                print(f'Incomplete final export: {error}', flush=True)
        if not recovered:
            partial = training / f'final-interrupted-{time_ns()}'
            final.parent.rename(partial)
            print(f'Retained interrupted export at {partial}', flush=True)
    if not recovered:
        reconcile_resume(training, args.steps)
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='2')
        with (root / 'training.log').open('a') as log:
            subprocess.run([sys.executable, 'scripts/distill.py', '--config', str(cfg_path), '--out', str(training)],
                           cwd=CODE, env=env, check=True, stdout=log, stderr=log)
        records = read_metrics(training / 'train_metrics.jsonl', args.steps)
    if not at_expected_steps(records, args.steps, args.steps) or not final.is_file():
        raise RuntimeError('Training stopped before the frozen update budget')
    write_atomic(done, json.dumps({'steps': args.steps, 'sha256': hash_file(final)}) + '\n')


if __name__ == '__main__':
    main()

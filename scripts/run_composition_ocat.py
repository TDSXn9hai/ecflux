"""Launch the OCAT comparison once the audited composition pilot reaches its gate."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from report_composition_pilot import validate_audit, validate_summary
from run_composition_pilot import EVAL_PYTHON, GEN_SEEDS, load
from train_composition_pilot import hash_file, write_atomic


CODE = Path(__file__).resolve().parents[1]
LANES = {561: '1,2', 562: '3,4'}
ARMS = {561: ('RF', 'OCAT'), 562: ('OCAT', 'RF')}
GATE_DEADLINE = datetime(2026, 12, 13, 20, 0, tzinfo=timezone.utc)
TRAIN_DEADLINE = datetime(2026, 12, 14, 3, 45, tzinfo=timezone.utc)
EVAL_DEADLINE = datetime(2026, 12, 14, 6, 15, tzinfo=timezone.utc)
REPORT_DEADLINE = datetime(2026, 12, 14, 7, tzinfo=timezone.utc)
RETRY_ATTEMPTS = 2


def utcnow():
    return datetime.now(timezone.utc)


def stamp():
    return utcnow().isoformat(timespec='seconds')


def note(message):
    print(f'{stamp()} {message}', flush=True)


def frozen_gate(pilot):
    summary = load(pilot / 'summary.json')
    audit = load(pilot / 'audit.json')
    validate_summary(summary)
    validate_audit(audit)
    main = summary['contrasts']['C-B']
    per_seed = {seed: {'C': value['C']['delta'], 'H': value['H']['delta']}
                for seed, value in main['per_training_seed'].items()}
    mean_c = main['pooled_descriptive']['C']
    passed = mean_c >= .01 and all(value['C'] >= 0 and value['H'] >= -.003 for value in per_seed.values())
    return {'passed': passed, 'per_training_seed': per_seed, 'mean_C': mean_c,
            'criteria': {'minimum_each_C': 0, 'minimum_mean_C': .01, 'minimum_each_H': -.003},
            'summary_sha256': hash_file(pilot / 'summary.json'), 'audit_sha256': hash_file(pilot / 'audit.json')}


def update_status(out, status, reason, gate=None):
    payload = {'status': status, 'reason': reason, 'updated_utc': stamp(), 'round1_gate': gate}
    write_atomic(out / 'status.json', json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    note(reason)


def gpu_free(card):
    output = subprocess.check_output(['nvidia-smi', '-i', card, '--query-compute-apps=pid',
                                      '--format=csv,noheader,nounits'], text=True)
    return not output.strip()


def claim_idle(cards, deadline):
    while utcnow() < deadline:
        available = next((device for device in cards if all(gpu_free(gpu) for gpu in device.split(','))), None)
        if available:
            return available
        time.sleep(30)
    raise TimeoutError('授权 GPU 在任务截止前未空出')


def start(log, device, cmd, **override):
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='2',
               CUDA_VISIBLE_DEVICES=device, **override)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        child = subprocess.Popen(list(map(str, [sys.executable, '-u', *cmd])), cwd=CODE, env=env,
                                 stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
                                 start_new_session=True)
    note(f'PID {child.pid}, GPU {device or "CPU"}, {log}')
    return child


def finish(child, log, deadline):
    try:
        code = child.wait(timeout=max(0, (deadline - utcnow()).total_seconds()))
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        raise TimeoutError(f'超过任务截止时间，见 {log.name}') from exc
    if code:
        raise subprocess.CalledProcessError(code, str(log))


def run(log, device, cmd, deadline, **override):
    finish(start(log, device, cmd, **override), log, deadline)


def render(out):
    run(out / 'report.log', '', ['scripts/report_composition_ocat.py', '--root', out], REPORT_DEADLINE)


def pilot_supervisor_alive(pilot):
    monitor = pilot / 'monitor.log'
    pids = re.findall(r'Pilot supervisor PID (\d+)', monitor.read_text()) if monitor.is_file() else []
    if not pids:
        return None
    try:
        return b'/reproduction/supervise.py' in (Path('/proc') / pids[-1] / 'cmdline').read_bytes()
    except FileNotFoundError:
        return False


def current_state(pilot):
    while utcnow() < GATE_DEADLINE:
        if all((pilot / file).is_file() for file in ('summary.json', 'audit.json', 'RESULTS.md')):
            return frozen_gate(pilot)
        if pilot_supervisor_alive(pilot) is False:
            raise RuntimeError('首轮监控进程已结束，复查首轮审计未齐全')
        time.sleep(60)
    return None


def prepare_data(repo, pilot, out):
    cpu = ['scripts/composition_ocat_data.py', '--repo-root', repo, '--pilot', pilot, '--out', out, '--phase']
    new_prompts = out / 'prompts/new_candidate_prompts.jsonl'
    if not (out / 'prompts/manifest.json').is_file():
        run(out / 'data/prepare.log', '', [*cpu, 'prepare'], TRAIN_DEADLINE)
    prepared = load(out / 'prompts/manifest.json')
    if hash_file(new_prompts) != prepared['files']['prompts/new_candidate_prompts.jsonl']:
        raise ValueError('冻结反转提示词的指纹不符')
    teacher = load(pilot / 'teacher_selection.json')['teacher']
    if new_prompts.stat().st_size:
        device = claim_idle(('1', '2', '3'), TRAIN_DEADLINE)
        log = out / 'data/reversals.log'
        candidates = ['scripts/composition_pilot_candidates.py', '--repo-root', repo, '--model', teacher,
                      '--eval-python', EVAL_PYTHON, '--prompts', new_prompts,
                      '--out', out / 'teachers/reversals', '--draws', 4]
        for retry in range(RETRY_ATTEMPTS):
            try:
                run(log, device, candidates, TRAIN_DEADLINE)
                break
            except subprocess.CalledProcessError:
                if retry + 1 == RETRY_ATTEMPTS:
                    raise
                note('候选图任务重试，保留已生成的 PNG')
    run(out / 'data/assemble.log', '', [*cpu, 'assemble'], TRAIN_DEADLINE)


def directory(out, arm, seed):
    return out / 'runs' / arm / f'seed_{seed}'


def train(repo, out, arm, seed):
    run_dir = directory(out, arm, seed)
    arm_args = ['scripts/train_composition_ocat.py', '--repo-root', repo, '--out', out,
                '--arm', arm, '--seed', seed, '--deadline', TRAIN_DEADLINE.replace(minute=40).isoformat()]
    cmd = ['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2', *arm_args]
    for retry in range(RETRY_ATTEMPTS):
        try:
            if not (run_dir / 'completed.json').is_file():
                run(run_dir / 'preflight.log', '', [*arm_args, '--preflight'], TRAIN_DEADLINE)
                gpu_set = claim_idle((LANES[seed],), TRAIN_DEADLINE)
                log = run_dir / 'driver_train.log'
                run(log, gpu_set, cmd, TRAIN_DEADLINE)
            receipt = load(run_dir / 'completed.json')
            if receipt['steps'] != 800 or hash_file(run_dir / 'training/final/model.safetensors') != receipt['sha256']:
                raise ValueError(f'{arm}/{seed} 训练回执不符')
        except subprocess.CalledProcessError:
            if retry + 1 == RETRY_ATTEMPTS:
                raise
            note(f'{arm}/{seed} 尝试从已保存快照续训')
        else:
            return


def evaluate(repo, out, arm, seed, device, gen):
    run_dir = directory(out, arm, seed)
    dest = run_dir / 'evaluation' / f'seed_{gen}'
    if (dest / 'quality.json').is_file():
        return
    log = run_dir / 'evaluation' / f'seed_{gen}.log'
    cmd = ['scripts/task1_quality.py', '--pipeline', repo / 'weights/FLUX.2-klein-base-4B',
           '--student', run_dir / 'training/final', '--pexels', out / 'data/hps_holdout.jsonl',
           '--composition', out / 'prompts/eval_256.jsonl', '--out', dest, '--repo-root', repo,
           '--eval-python', EVAL_PYTHON, '--seed', gen, '--deadline', EVAL_DEADLINE.isoformat(),
           '--counting-policy', 'target_only_v2']
    for retry in range(RETRY_ATTEMPTS):
        try:
            claim_idle((device,), EVAL_DEADLINE)
            run(log, device, cmd, EVAL_DEADLINE,
                HPSV2_CHECKPOINT=str(repo / 'weights/hpsv2/HPS_v2.1_compressed.pt'))
            return
        except subprocess.CalledProcessError:
            if retry + 1 == RETRY_ATTEMPTS:
                raise
            note(f'{arm}/{seed}/{gen} 复用已写入的样本并重试评价')


def wait_for_pilot_gen(pilot):
    # Saving the first scorer input indicates all four GPU generation runs finished.
    while pilot_supervisor_alive(pilot) and not any((pilot / 'geneval/runs').glob('*/*/score_inputs.json')):
        if utcnow() >= TRAIN_DEADLINE:
            raise TimeoutError('首轮 GenEval 流程未在训练截止前释放 GPU4')
        time.sleep(30)


def lane(repo, pilot, out, seed):
    from concurrent.futures import ThreadPoolExecutor

    if seed == 562:
        note('GPU3/4 等待首轮 GenEval 推理释放 GPU4')
        wait_for_pilot_gen(pilot)
    for arm in ARMS[seed]:
        train(repo, out, arm, seed)
    # Evaluate both draws concurrently after training. Each card keeps the same generation seed for both arms.
    with ThreadPoolExecutor(max_workers=2) as threads:
        def evaluate_draw(device, gen):
            for arm in ARMS[seed]:
                evaluate(repo, out, arm, seed, device, gen)

        results = [threads.submit(evaluate_draw, device, gen)
                   for device, gen in zip(LANES[seed].split(','), GEN_SEEDS)]
        for result in results:
            result.result()


def monitor_lanes(out, lanes):
    deadline = EVAL_DEADLINE.replace(minute=20)
    while any(child.poll() is None for child, _ in lanes.values()) and utcnow() < deadline:
        trained = sum(1 for _ in out.glob('runs/*/*/completed.json'))
        evaluated = sum(1 for _ in out.glob('runs/*/*/evaluation/seed_*/quality.json'))
        steps = []
        for metrics in sorted(out.glob('runs/*/*/training/train_metrics.jsonl')):
            lines = metrics.read_text().splitlines()
            if lines:
                try:
                    steps.append(f"{'/'.join(metrics.parts[-4:-2])}={json.loads(lines[-1])['step']}")
                except (json.JSONDecodeError, KeyError):
                    continue
        note(f'第二轮训练 {trained}/4，评测 {evaluated}/8。最近步进 {", ".join(steps)}')
        for _ in range(20):
            if all(child.poll() is not None for child, _ in lanes.values()) or utcnow() >= deadline:
                break
            time.sleep(30)
    errors = []
    for child, log in lanes.values():
        try:
            finish(child, log, deadline)
        except (subprocess.CalledProcessError, TimeoutError) as error:
            errors.append(str(error))
    if errors:
        raise RuntimeError('，'.join(errors))


def preserve_incomplete_pilot(pilot):
    if (pilot / 'RESULTS.md').exists() or pilot_supervisor_alive(pilot) is not False:
        return
    trained = sum(1 for _ in pilot.glob('runs/*/*/completed.json'))
    evaluated = sum(1 for _ in pilot.glob('runs/*/*/evaluation/seed_*/quality.json'))
    lines = ['# EC-FLUX 首轮组合数据与蒸馏短筛', '',
             '**主实验未通过完整结项审计，筛选效果未判定。**', '',
             f'监控停止时写有 {trained}/8 份训练回执和 {evaluated}/16 份学生评测。', '',
             '运行配置、未完成产物和已记录的异常可在本目录复查。', '',
             '[实验协议](PROTOCOL.md) · [监控日志](monitor.log) · [GPU4 日志](lane_4.log)', '']
    write_atomic(pilot / 'RESULTS.md', '\n'.join(lines))


def run_round(repo, pilot, out):
    update_status(out, 'waiting', '等待首轮独立审计及报告')
    render(out)
    gate = None
    try:
        gate = current_state(pilot)
        if gate is None:
            update_status(out, 'skipped', '可用时间内未取得完整的首轮结项审计，第二轮未启动', gate)
        elif not gate['passed']:
            update_status(out, 'skipped', '首轮验真筛选未达到预设门槛，第二轮未启动', gate)
        else:
            update_status(out, 'preparing', '首轮通过预设门槛，开始准备第二轮反事实图文对', gate)
            render(out)
            prepare_data(repo, pilot, out)
            update_status(out, 'running', '开始第二轮配对训练及评价', gate)
            lanes = {}
            for seed in LANES:
                log = out / f'lane_{seed}.log'
                args = ['scripts/run_composition_ocat.py', '--repo-root', repo, '--pilot', pilot, '--out', out, '--lane', seed]
                lanes[seed] = start(log, '', args), log
            monitor_lanes(out, lanes)
            update_status(out, 'complete', '第二轮两种子训练与评价已完成', gate)
        render(out)
        if gate and gate['passed'] and load(out / 'summary.json')['status'] != 'complete':
            raise RuntimeError('结项汇总未通过完整性检查')
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        if gate is None:
            preserve_incomplete_pilot(pilot)
        update_status(out, 'incomplete', f'第二轮未形成完整结论。{error}', gate)
        render(out)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lane', type=int, choices=LANES)
    args = parser.parse_args()
    repo, pilot, out = (path.resolve() for path in (args.repo_root, args.pilot, args.out))
    if args.lane:
        if (not (out / 'status.json').is_file() or load(out / 'status.json')['status'] != 'running'
                or not frozen_gate(pilot)['passed']):
            raise ValueError('第二轮 GPU 作业要求首轮审计已通过门槛')
        lane(repo, pilot, out, args.lane)
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'supervise.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_round(repo, pilot, out)


if __name__ == '__main__':
    main()

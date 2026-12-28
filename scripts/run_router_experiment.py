"""Run the frozen EC-FLUX router experiments. Run from the repository root."""

import argparse
import fcntl
import json
import os
import queue
import signal
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ecflux.router.pairs import sha256_file  # noqa: E402

PY = ROOT / ".venv/bin/python"
EVAL = ROOT / ".venv-eval/bin/python"
CONFIG = ROOT / "configs/router_20261225.yaml"
EXP = yaml.safe_load(CONFIG.read_text())["experiment"]
DEADLINE = datetime.fromisoformat(EXP["end"]).timestamp()
CATEGORIES = ("complex", "3d_spatial", "color", "shape", "texture", "spatial", "numeracy", "non_spatial")


class Experiment:
    def __init__(self, root):
        self.root = root.resolve()
        self.logs = self.root / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.inventory = self.root / "data_v3/prompts.jsonl"
        self.models = self.root / "models"
        self.replay = self.root / "replay"
        self.seeds = EXP["seeds"]

    def command(self, task, gpu, script, *args, interpreter=PY):
        cmd = [str(interpreter), "-u", f"scripts/{script}.py", *map(str, args)]
        print(datetime.now().isoformat(timespec="seconds"), task, gpu, flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                   OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                   HF_HOME=str(ROOT / "weights/hf_home"), TRANSFORMERS_OFFLINE="1", MPLBACKEND="Agg")
        log = self.logs / f"{task}.log"
        start = time.time()
        if DEADLINE - start < 60:
            raise TimeoutError("Experiment deadline reached")
        record = dict(task=task, gpu=str(gpu), start=datetime.now().astimezone().isoformat(), argv=cmd,
                      source_sha256=sha256_file(ROOT / cmd[2]))
        with log.open("a", buffering=1) as output:
            print(json.dumps(record), file=output)
            process = subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT, cwd=ROOT,
                                       env=env, start_new_session=True)
            try:
                code = process.wait(timeout=DEADLINE - start)
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                os.killpg(process.pid, signal.SIGTERM)
                process.wait()
                raise
        record.update(seconds=time.time() - start, returncode=code)
        with (self.root / "commands.jsonl").open("a") as history:
            history.write(json.dumps(record) + "\n")
        if code:
            raise RuntimeError(f"{task} failed with {code}, see {log}")

    def phase(self, text):
        print(text, flush=True)
        (self.root / "phase.md").write_text(text + "\n", encoding="utf-8")

    def wait_development(self):
        base = self.root / "development"
        last_changed = time.monotonic()
        last_count = -1
        while time.time() < DEADLINE:
            indexes = list((base / "pairs").glob("*/shard-*/index.jsonl"))
            n = sum(1 for path in indexes for line in path.open("rb") if line.endswith(b"\n"))
            if n == 4480:
                return
            if n > 4480 or time.monotonic() - last_changed > 300:
                raise RuntimeError(f"Development generation stalled or inconsistent at {n} images")
            if n != last_count:
                last_count = n
                last_changed = time.monotonic()
            time.sleep(15)
        raise TimeoutError("Experiment deadline reached")

    def generate_test(self):
        self.command("generate-test", "0,1,2,3,4,5", "router_generate_batch", "--out", self.root,
                     "--prompts", self.inventory, "--split", "test", "--edge", 0, 1, "--cloud", 2, 3, 4, 5)

    def development_then_live(self):
        if not (self.replay / "frozen.json").exists():
            self.score("development", [6, 7])
            self.phase("开发集逐图评分和配对核验完成，正在训练 18 个模型并用校准集确定预算阈值。")
            self.fit()
        self.check_lock()
        if not (self.root / "live/summary.json").is_file():
            self.phase("阈值已锁定，正在两张 A800 上进行串行时延实测，每个策略 384 个请求。")
            self.live([6, 7])

    def pipeline(self):
        with (self.root / "pipeline.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.phase("正在生成开发集配对图像。4B 特征已缓存，正式清单为 data_v3。")
            self.wait_development()
            self.phase("正在生成测试图像并评测开发集。测试质量不参与选模和校准。")
            with ThreadPoolExecutor(max_workers=2) as pool:
                generation = pool.submit(self.generate_test)
                live = pool.submit(self.development_then_live)
                generation.result()
                self.phase("测试图像生成结束，正在核对分片、评分和配对。")
                self.score("test", [0, 1])
                live.result()
            self.phase("正在回放测试请求、复核同预算随机对照并生成置信区间。")
            self.compare()
            self.phase("生成、评分、训练、校准、回放和双卡时延实测已执行完毕，等待最终复核。")

    def cache(self, gpu):
        self.command("cache", gpu, "train_router", "--prompts", self.inventory, "--config", CONFIG,
                     "--out", self.models, "--cache-only")

    def benchmark(self, split, side, category, gpu):
        base = self.root / split
        self.command(f"{split}-{side}-{category}", gpu, "run_router_bench", "--model-id", side,
                     "--pairs", base / "pairs", "--prompts", self.inventory, "--out", base / "bench",
                     "--category", category, "--seeds", *self.seeds)

    def ready(self, gpus):
        """Score complete categories during generation. The final pass revalidates them."""
        base = self.root / "test"
        while not (self.root / "live/summary.json").exists():
            if time.time() >= DEADLINE or (base / "audit_edge.json").exists():
                return
            time.sleep(15)
        self.check_lock()
        self.phase("时延实测已完成，正在生成其余测试图像并为已集齐的类别评分。")
        attempted = set()
        while time.time() < DEADLINE and not (base / "audit_edge.json").exists():
            counts = Counter()
            for path in (base / "pairs").glob("*/shard-*/index.jsonl"):
                with path.open("rb") as stream:
                    for line in stream:
                        if line.endswith(b"\n"):
                            row = json.loads(line)
                            counts[row["model_id"], row["category"]] += 1
            # Leave ample time before the final pass starts on the other GPUs.
            if sum(n for (side, _), n in counts.items() if side == "cloud") >= 8800:
                return
            jobs = [(side, cat) for cat in CATEGORIES for side in ("edge", "cloud")
                    if counts[side, cat] == 300 * len(self.seeds) and (side, cat) not in attempted
                    and not (base / "bench" / side / cat / "per_image.jsonl").exists()]
            if not jobs:
                time.sleep(30)
                continue
            with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
                futures = []
                for gpu, (side, cat) in zip(gpus, jobs):
                    attempted.add((side, cat))
                    futures.append(pool.submit(self.benchmark, "test", side, cat, gpu))
                for future in futures:
                    try:
                        future.result()
                    except RuntimeError as exc:
                        print(f"Retry during final pass: {exc}", flush=True)

    def score(self, split, gpus):
        base = self.root / split
        sides = ("edge", "cloud")
        for side in sides:
            self.command(f"{split}-audit-{side}", "", "audit_router_generation", "--out", self.root,
                         "--split", split, "--model-id", side)
        work = queue.Queue()
        for category in (*CATEGORIES[:2], "aux", *CATEGORIES[2:]):
            for side in sides:
                work.put((side, category))

        def worker(gpu):
            errors = []
            while True:
                try:
                    side, category = work.get_nowait()
                except queue.Empty:
                    return errors
                name = f"{split}-{side}-{category}"
                common = ("--model-id", side, "--pairs", base / "pairs")
                for attempt in range(2):
                    try:
                        if category == "aux":
                            self.command(name, gpu, "score_router_aux", *common,
                                         "--out", base / "aux", "--batch-size", 1)
                        else:
                            self.benchmark(split, side, category, gpu)
                        break
                    except RuntimeError as exc:
                        print(exc, flush=True)
                        if attempt:
                            errors.append(str(exc))
                        else:
                            time.sleep(10)

        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            errors = [error for group in pool.map(worker, gpus) for error in group]
        if errors:
            raise RuntimeError("\n".join(errors))
        self.labels(split)

    def labels(self, split):
        base = self.root / split
        splits = ["test"] if split == "test" else ["train", "dev", "calib"]
        self.command(f"{split}-labels", "", "build_router_labels", "--prompts", self.inventory,
                     "--pairs", base / "pairs", "--bench", base / "bench", "--aux", base / "aux",
                     "--splits", *splits, "--seeds", *self.seeds, "--out", base / "labels")

    def fit(self):
        if (self.replay / "frozen.json").is_file():
            self.check_lock()
            print("Verified existing model and thresholds. Skipping training.")
            return
        labels = self.root / "development/labels"
        self.command("train", "", "train_router", "--prompts", self.inventory, "--labels", labels / "labels.jsonl",
                     "--config", CONFIG, "--out", self.models)
        self.command("calibrate", "", "replay_router", "calibrate", "--predictions", self.models / "predictions.jsonl",
                     "--pairs", labels / "requests.jsonl", "--out", self.replay, "--budgets", *EXP["budgets"])
        lock = {str(path.relative_to(self.root)): sha256_file(path) for path in [
            self.inventory, self.models / "predictions.jsonl", self.models / "manifest.json",
            self.models / "bce/emb+struct/seed_42/router.pt", self.replay / "thresholds.json"]}
        (self.replay / "frozen.json").write_text(json.dumps(lock, indent=2) + "\n")

    def check_lock(self):
        path = self.replay / "frozen.json"
        frozen = json.loads(path.read_text())
        for key, digest in frozen.items():
            if digest != sha256_file(self.root / key):
                raise ValueError(f"Frozen artifact changed: {key}")

    def compare(self):
        self.check_lock()
        labels = self.root / "test/labels"
        predictions = self.models / "predictions.jsonl"
        self.command("replay", "", "replay_router", "replay", "--predictions", predictions,
                     "--pairs", labels / "requests.jsonl", "--out", self.replay, "--random-repeats", 20)
        self.command("summary", "", "summarize_router", "--replay", self.replay, "--out", self.root / "results",
                     "--seed", EXP["bootstrap"]["seed"], "--draws", EXP["bootstrap"]["draws"], interpreter=EVAL)
        self.command("classification", "", "evaluate_router_predictions", "--predictions", predictions,
                     "--labels", labels / "labels.jsonl", "--out", self.root / "classification")

    def live(self, gpus):
        self.check_lock()
        if len(gpus) != 2:
            raise ValueError("Two GPUs required for the serial latency experiment")
        policies = json.loads((self.replay / "thresholds.json").read_text())["policies"]
        params = {p["strategy"]: p for p in policies if all(p[k] == v for k, v in EXP["primary"].items())}
        cascade = params["cascade"]
        self.command("live", ",".join(map(str, gpus)), "benchmark_router_live",
                     "--router", self.models / "bce/emb+struct/seed_42/router.pt",
                     "--prompts", self.inventory.with_name("latency_prompts.jsonl"),
                     "--tau", params["direct"]["tau"], "--cascade-tau", cascade["tau"],
                     "--band", cascade["band"], "--hps-gate", cascade["hps_gate"],
                     "--warmup", 3, "--out", self.root / "live")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cache", "score", "labels", "fit", "compare", "live", "pipeline", "ready"))
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/router_20261225")
    parser.add_argument("--split", choices=("development", "test"))
    parser.add_argument("--gpus", type=int, nargs="+")
    args = parser.parse_args()
    if args.stage in ("cache", "score", "live", "ready") and (not args.gpus or len(set(args.gpus)) != len(args.gpus)):
        parser.error("specify distinct --gpus")
    if args.stage in ("score", "labels") and not args.split:
        parser.error("supply --split")
    run = Experiment(args.out)
    if args.stage == "pipeline":
        run.pipeline()
    elif args.stage == "ready":
        run.ready(args.gpus)
    elif args.stage == "cache":
        run.cache(args.gpus[0])
    elif args.stage == "score":
        run.score(args.split, args.gpus)
    elif args.stage == "labels":
        run.labels(args.split)
    elif args.stage == "live":
        run.live(args.gpus)
    elif args.stage == "fit":
        run.fit()
    else:
        run.compare()


if __name__ == "__main__":
    main()

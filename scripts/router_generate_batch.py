"""Run resumable single-request generator shards on disjoint GPU sets."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ecflux.router.pairs import read_prompt_jsonl, sha256_file  # noqa: E402


def run_shard(gpu, name, command, logs, deadline):
    with (logs / f"{name}.log").open("a", buffering=1) as log:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4",
                   TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        for attempt in range(3):
            remaining = deadline - time.time()
            if remaining < 60:
                raise TimeoutError("Experiment deadline reached")
            print(f"{datetime.now().astimezone().isoformat()} GPU {gpu} attempt {attempt + 1} {name}", flush=True)
            print(json.dumps({"argv": command, "gpu": gpu, "attempt": attempt + 1}), file=log)
            result = subprocess.run(command, env=env, cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=remaining)
            if result.returncode == 0:
                print(f"{datetime.now().astimezone().isoformat()} GPU {gpu} completed {name}", flush=True)
                return
            time.sleep(15)
    raise RuntimeError(f"shard {name} failed on GPU {gpu}, see {log.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/router_20261225.yaml")
    parser.add_argument("--split", choices=("development", "test"), required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--edge", type=int, nargs="*", default=[])
    parser.add_argument("--cloud", type=int, nargs="*", default=[])
    parser.add_argument("--reuse-pilot", type=Path)
    args = parser.parse_args()
    devices = args.edge + args.cloud
    if not devices or len(devices) != len(set(devices)) or min(devices) < 0:
        parser.error("provide disjoint GPU lists")
    cfg = yaml.safe_load(args.config.read_text())
    exp = cfg["experiment"]
    deadline = datetime.fromisoformat(exp["end"]).timestamp()
    rows = read_prompt_jsonl(args.prompts)
    root = args.out.resolve() / args.split
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    tasks = []
    for side, gpus, size in (("edge", args.edge, "4B"), ("cloud", args.cloud, "9B")):
        if not gpus:
            continue
        info = dict(input_sha256=sha256_file(args.prompts), config_sha256=sha256_file(args.config),
                    seeds=exp["seeds"], shards=len(gpus),
                    expected=len(exp["seeds"]) * sum((r["split"] == "test") == (args.split == "test")
                                                     for r in rows))
        manifest = root / f"generation_{side}.json"
        if manifest.exists() and json.loads(manifest.read_text()) != info:
            raise ValueError(f"generation protocol changed for {side}, use a new directory")
        manifest.write_text(json.dumps(info, indent=2) + "\n")
        for i, gpu in enumerate(gpus):
            command = [sys.executable, "-u", "scripts/generate_router_pairs.py",
                       "--prompts", str(args.prompts.resolve()), "--out", str(root / "pairs"),
                       "--model-id", side, "--pipeline", f"weights/FLUX.2-klein-base-{size}",
                       "--split", args.split, "--seeds", *map(str, exp["seeds"]),
                       "--num-shards", str(len(gpus)), "--shard-id", str(i)]
            for key in ("height", "width", "steps", "guidance_scale"):
                command.extend(["--" + key.replace("_", "-"), str(cfg["collab"][key])])
            if side == "edge":
                command.extend(["--transformer", exp["edge_transformer"]])
            if args.reuse_pilot:
                command.extend(["--reuse-pilot", str(args.reuse_pilot.resolve())])
            tasks.append((gpu, f"{side}-{i}", command, logs, deadline))
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = [pool.submit(run_shard, *task) for task in tasks]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()

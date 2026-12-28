"""Time five policies on a frozen test-only prompts.jsonl, seeds 701 through 704.

Use two local A800s, one request at a time. Supply frozen calibration parameters.
The direct and cascade runs determine the exact cloud counts for the random runs.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.model import ComplexityRouter  # noqa: E402
from ecflux.router.pairs import build_jobs, read_prompt_jsonl, sha256_file  # noqa: E402
from ecflux.router.policies import random_mask  # noqa: E402
from ecflux.utils import save_json  # noqa: E402
from scripts.collab_infer import load_system, run_requests  # noqa: E402
from scripts.generate_router_pairs import DEFAULT_EDGE_TRANSFORMER, model_fingerprint  # noqa: E402

SEEDS = (701, 702, 703, 704)
SAMPLING = dict(height=512, width=512, steps=20, guidance_scale=4.0)
EDGE = ROOT / "weights" / "FLUX.2-klein-base-4B"
CLOUD = ROOT / "weights" / "FLUX.2-klein-base-9B"


def read_requests(path):
    rows = read_prompt_jsonl(path)
    if not rows or any(row["split"] != "test" for row in rows):
        raise ValueError("provide a nonempty test-only prompts.jsonl subset")
    # Match replay's random-mask order. Retain original indices for image evaluation.
    jobs = build_jobs(rows, "test", SEEDS, pilot_only=False, shard_id=0, num_shards=1)
    requests = []
    for i, job in enumerate(jobs):
        idx, k = divmod(i, len(SEEDS))
        row = rows[idx]
        requests.append(dict(job._asdict(), idx=idx, k=k, group_id=row.get("group_id"),
                             official_idx=row.get("official_idx")))
    return sorted(requests, key=lambda r: (r["prompt_id"], r["seed"]))


def benchmark(system, requests, out, *, warmup=2, random_seeds=(0,), save_images=False):
    """Run fresh generations for each policy. Reuse a matched random run for equal counts."""
    if not requests or warmup < 1 or not random_seeds or len(set(random_seeds)) != len(random_seeds):
        raise ValueError("expected requests, positive warmup and distinct random seeds")
    for i in range(warmup):
        request = requests[i % len(requests)]
        system.warmup(request["prompt"], request["seed"])

    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    with (out / "routes.jsonl").open("w", encoding="utf-8") as log:
        def run(strategy, *, target=None, seed=None, matched=None):
            routed = strategy in ("direct", "cascade")
            cascade = strategy == "cascade"
            name = strategy if seed is None else f"random-{target}-{seed}"
            policy = dict(policy_id=name, strategy=strategy, random_seed=seed, matched_to=matched,
                          objective=None, features=None, train_seed=None, tau=None, band=None, hps_gate=None)
            if routed:
                rule = system.objective == "rule"
                policy.update(objective=system.objective, features="struct" if rule else system.router.features,
                              train_seed=0 if rule else system.router.extra.get("train_seed"),
                              tau=system.cascade_tau if cascade else system.tau,
                              band=system.band if cascade else 0.0, hps_gate=system.hps_gate if cascade else None)
            mask = None if seed is None else random_mask(len(requests), target, seed)
            images = out / name / "images" if save_images else None
            summary = run_requests(system, requests, policy, log, mask=mask, images=images)
            if target is not None and summary["cloud_calls"] != target:
                raise RuntimeError(f"{name} failed to match {target} cloud calls")
            summaries.append(summary)
            return summary["cloud_calls"]

        run("edge")
        run("cloud")
        matches = {}
        for strategy in ("direct", "cascade"):
            matches.setdefault(run(strategy), []).append(strategy)
        for target, strategies in sorted(matches.items()):
            for seed in random_seeds:
                run("random", target=target, seed=seed, matched=strategies)

    summary = {"n_requests_per_policy": len(requests), "policies": summaries}
    save_json(summary, out / "summary.json")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--router", type=Path, help="ComplexityRouter checkpoint with extra.objective")
    model.add_argument("--rule", action="store_true", help="Use the structural rule for both routed policies")
    parser.add_argument("--tau", type=float, required=True, help="Frozen direct threshold")
    parser.add_argument("--cascade-tau", type=float, help="Frozen cascade threshold, defaults to --tau")
    parser.add_argument("--band", type=float, required=True)
    parser.add_argument("--hps-gate", "--hps_gate", type=float, required=True)
    parser.add_argument("--edge-device", "--edge_device", default="cuda:0")
    parser.add_argument("--cloud-device", "--cloud_device", default="cuda:1")
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--warmup", type=int, default=2, help="Untimed iterations of all backends")
    parser.add_argument("--save-images", action="store_true")
    args = parser.parse_args(argv)
    if args.cascade_tau is None:
        args.cascade_tau = args.tau
    if not all(map(math.isfinite, (args.tau, args.cascade_tau, args.band, args.hps_gate))) or args.band < 0:
        parser.error("thresholds must be finite and band must be nonnegative")
    if args.warmup < 1 or len(set(args.random_seeds)) != len(args.random_seeds):
        parser.error("expected positive warmup and distinct random seeds")
    devices = [torch.device(d) for d in (args.edge_device, args.cloud_device)]
    if any(d.type != "cuda" or d.index is None for d in devices) or devices[0] == devices[1]:
        parser.error("use two distinct indexed CUDA devices")
    requests = read_requests(args.prompts)
    router = ComplexityRouter.load(args.router) if args.router else None
    if router is not None and router.extra.get("objective") not in ("bce", "regression"):
        parser.error("expected checkpoint extra.objective of bce or regression")
    generation = dict(**SAMPLING, dtype="bf16", max_sequence_length=512)
    models = {}
    for side, pipeline, transformer, device in (
        ("edge", EDGE.resolve(), DEFAULT_EDGE_TRANSFORMER.resolve(), args.edge_device),
        ("cloud", CLOUD.resolve(), None, args.cloud_device),
    ):
        models[side] = dict(
            device=device, gpu=torch.cuda.get_device_name(device), pipeline=str(pipeline),
            transformer=str(transformer) if transformer else None,
            fingerprint=model_fingerprint(side, pipeline, transformer, dict(generation, device=device)),
        )
    hps = Path(os.environ.get("HPSV2_CHECKPOINT") or ROOT / "weights" / "hpsv2" / "HPS_v2.1_compressed.pt")
    manifest = dict(
        scope="local two-GPU simulation, serial, no network or queue", concurrency=1,
        timing="synchronized wall seconds excluding load, warmup and I/O. cloud_gpu_s uses CUDA events",
        prompts=str(args.prompts.resolve()), prompts_sha256=sha256_file(args.prompts),
        generation_seeds=SEEDS, random_seeds=args.random_seeds, warmup=args.warmup, generation_config=generation,
        models=models, torch_version=torch.__version__, hps_version="v2.1",
        hps_sha256=sha256_file(hps) if hps.is_file() else None,
        router=str(args.router.resolve()) if args.router else None,
        router_sha256=sha256_file(args.router) if args.router else None,
        objective=router.extra["objective"] if router else "rule",
        tau=args.tau, cascade_tau=args.cascade_tau, band=args.band, hps_gate=args.hps_gate,
        save_images=args.save_images,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    save_json(manifest, args.out / "manifest.json")
    system = load_system(
        edge_pipeline=EDGE.resolve(), edge_transformer=DEFAULT_EDGE_TRANSFORMER.resolve(),
        cloud_pipeline=CLOUD.resolve(), edge_device=args.edge_device, cloud_device=args.cloud_device,
        sampling=SAMPLING, router=router, rule=args.rule, tau=args.tau, cascade_tau=args.cascade_tau,
        band=args.band, hps_gate=args.hps_gate,
    )
    summary = benchmark(system, requests, args.out, warmup=args.warmup, random_seeds=args.random_seeds,
                        save_images=args.save_images)
    for row in summary["policies"]:
        print(f"{row['policy_id']} n={row['n']} cloud={row['cloud_calls']} failures={row['failures']} "
              f"p50_s={row['p50_latency_s']} p95_s={row['p95_latency_s']}")


if __name__ == "__main__":
    main()

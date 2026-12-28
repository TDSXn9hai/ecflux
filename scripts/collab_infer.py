"""Single-policy inference. Use benchmark_router_live.py for matched five-policy timing.

python scripts/collab_infer.py --config configs/router.yaml --prompts data/test_prompts.txt \
    --edge_transformer outputs/distill/full/final --router outputs/router/default/router.pt --out outputs/collab/router
python scripts/collab_infer.py ... --set collab.mode=random collab.random_ratio=0.3
"""

import json
import sys
from contextlib import nullcontext
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.collab import EdgeCloudSystem, summarize  # noqa: E402
from ecflux.router.model import ComplexityRouter  # noqa: E402
from ecflux.router.policies import random_mask  # noqa: E402
from ecflux.utils import get_dtype, read_prompts, save_json  # noqa: E402
from scripts._common import base_parser, init  # noqa: E402


def T2IGenerator(*args, **kwargs):
    """Keep the original module-level factory without importing diffusers for CLI parsing."""
    from ecflux.generation import T2IGenerator as generator

    return generator(*args, **kwargs)


def load_system(*, edge_pipeline, edge_transformer, cloud_pipeline, edge_device, cloud_device,
                sampling, router, tau, band, hps_gate, cascade_tau=None, rule=False,
                mode="cascade", dtype="bf16", max_sequence_length=512):
    """Load all needed backends before timing any requests."""
    def load(pipeline, transformer, device):
        with torch.cuda.device(device) if torch.device(device).type == "cuda" else nullcontext():
            return T2IGenerator(str(pipeline), str(transformer) if transformer else None, device=device,
                                dtype=get_dtype(dtype), max_sequence_length=max_sequence_length)

    edge = load(edge_pipeline, edge_transformer, edge_device) if mode != "cloud" else None
    cloud = load(cloud_pipeline, None, cloud_device) if mode != "edge" else None
    hps = None
    if mode == "cascade":
        from ecflux.metrics import HPSv2Scorer

        hps = HPSv2Scorer(version="v2.1", device=edge_device, batch_size=1)

    def edge_fn(prompt, seed, emb):
        return edge([prompt], seed=seed, prompt_embeds=emb, **sampling)[0]

    def cloud_fn(prompt, seed, emb):
        return cloud([prompt], seed=seed, **sampling)[0]

    return EdgeCloudSystem(edge_fn, cloud_fn, router, edge.text_encoder if edge else None,
                           tau=tau, band=band, cascade_tau=cascade_tau, hps_scorer=hps, hps_gate=hps_gate,
                           mode=mode, edge_device=edge_device, cloud_device=cloud_device, rule=rule)


def run_requests(system, requests, policy, stream, *, mask=None, images=None):
    """Stream all attempts. Keep only successful saved images in the evaluation index."""
    results = []
    if images is not None:
        images.mkdir(parents=True, exist_ok=True)
    with (images / "index.jsonl").open("w", encoding="utf-8") if images else nullcontext() as index:
        for i, request in enumerate(requests):
            r = system(request["prompt"], request["seed"], strategy=policy["strategy"],
                       random_cloud=mask[i] if mask is not None else None)
            path = None
            if index and r.status == "ok":
                dest = images / f"{request['idx']:05d}_{request['k']}.png"
                try:
                    r.image.save(dest)
                    path = str(dest)
                except Exception as exc:
                    r.fail("save", exc)
            r.image = None
            results.append(r)
            row = {**request, **policy, **r.record(), "path": path}
            line = json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            stream.write(line)
            stream.flush()
            if path:
                index.write(line)
    return {**policy, **summarize(results)}


def main():
    p = base_parser(__doc__, "configs/router.yaml")
    p.add_argument("--prompts", required=True)
    p.add_argument("--edge_transformer", "--edge-transformer", default="outputs/stage5_apra/main_long/final")
    p.add_argument("--router", default=None)
    p.add_argument("--rule", action="store_true")
    p.add_argument("--tau", type=float, default=None, help="覆盖 router.pt 中校准得到的阈值")
    p.add_argument("--band", type=float)
    p.add_argument("--hps-gate", "--hps_gate", type=float)
    p.add_argument("--edge_device", "--edge-device", default="cuda")
    p.add_argument("--cloud_device", "--cloud-device", default="cuda")
    p.add_argument("--cloud-count", type=int, help="Exact number of random cloud requests")
    args = p.parse_args()
    cfg = init(args)
    out = Path(args.out or "outputs/collab/default")
    out.mkdir(parents=True, exist_ok=True)
    c = dict(cfg["collab"])
    for name in ("band", "hps_gate"):
        if vars(args).get(name) is not None:
            c[name] = vars(args)[name]
    rule = getattr(args, "rule", False)
    prompts = read_prompts(args.prompts)
    mode = c["mode"]
    if mode == "router":
        mode = "cascade" if c.get("cascade") else "direct"
    router = None
    tau = args.tau
    if mode in ("direct", "cascade") and not rule:
        if not args.router:
            p.error("--router or --rule required for direct/cascade")
        router = ComplexityRouter.load(args.router)
        if tau is None:
            tau = router.extra.get("tau")
    mask = None
    if mode == "random":
        count = getattr(args, "cloud_count", None)
        if count is None:
            count = round(len(prompts) * c["random_ratio"])
        mask = random_mask(len(prompts), count, cfg["seed"])
    system = load_system(
        edge_pipeline=cfg["paths"]["student_pipeline"], edge_transformer=args.edge_transformer,
        cloud_pipeline=cfg["paths"]["teacher_pipeline"], edge_device=args.edge_device, cloud_device=args.cloud_device,
        sampling={k: c[k] for k in ("height", "width", "steps", "guidance_scale")}, router=router,
        tau=tau if tau is not None else 0.5, band=c.get("band", 0.0), hps_gate=c.get("hps_gate", 0.25),
        rule=rule, mode=mode, dtype=cfg.get("dtype", "bf16"), max_sequence_length=cfg["data"]["max_sequence_length"],
    )
    requests = [dict(idx=i, k=0, prompt=pr, seed=cfg["seed"]) for i, pr in enumerate(prompts)]
    with (out / "routes.jsonl").open("w", encoding="utf-8") as stream:
        s = run_requests(system, requests, {"strategy": mode}, stream, mask=mask, images=out / "images")
    save_json(s, out / "summary.json")
    print(json.dumps(s, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

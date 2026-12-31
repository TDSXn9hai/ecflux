"""Measure stored weight changes relative to the same stage 5 initialization."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch

from stage7_images import write
from stage7_train import ROOT, OUT


def measure(reference, target):
    total = defaultdict(lambda: [0, 0, 0., 0.])
    with safe_open(reference, framework="pt", device="cpu") as ref, \
            safe_open(target, framework="pt", device="cpu") as run:
        if ref.keys() != run.keys():
            raise ValueError("mismatched model keys")
        for key in ref.keys():
            a, b = ref.get_tensor(key), run.get_tensor(key)
            if a.shape != b.shape:
                raise ValueError(f"mismatched shape at {key}")
            group = key.split(".")[0]
            for x, y in zip(a.flatten().split(2**21), b.flatten().split(2**21), strict=True):
                x, y = x.float(), y.float()
                delta = y - x
                values = (x.numel(), torch.count_nonzero(delta).item(),
                          x.square().sum(dtype=torch.float64).item(),
                          delta.square().sum(dtype=torch.float64).item())
                if not all(map(math.isfinite, values)):
                    raise ValueError(f"nonfinite weight at {key}")
                for cat in (group, "overall"):
                    for i, value in enumerate(values):
                        total[cat][i] += value
    return {name: dict(parameters=n, changed=k, fraction=k/n, rms=math.sqrt(sse/n),
                       relative_l2=math.sqrt(sse/norm) if norm else None)
            for name, (n, k, norm, sse) in total.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+")
    p.add_argument("--snapshot", default="final")
    p.add_argument("--ref", type=Path, default=ROOT / "outputs/stage5_apra/main/pruned")
    args = p.parse_args()
    dest = OUT / "weight_change"
    dest.mkdir(exist_ok=True)
    for model in args.models:
        folder = OUT / "train" / model
        if args.snapshot == "final" and not (folder / "complete.json").exists():
            raise ValueError(f"incomplete model {model}")
        target = folder / args.snapshot / "model.safetensors"
        ref = args.ref / "model.safetensors"
        summary = measure(str(ref), str(target))
        write(dest / f"{model}_{args.snapshot}.json", json.dumps(
            dict(reference=str(ref), target=str(target), groups=summary), indent=2, allow_nan=False))
        print(model, args.snapshot, summary["overall"], flush=True)

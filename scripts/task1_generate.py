"""Generate evaluation-only images with stable IDs and explicit sampling settings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--per-category", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.records.open()]
    seen, chosen = {}, []
    for row in rows:
        category = row.get("category", "pexels")
        if args.per_category and seen.get(category, 0) >= args.per_category:
            continue
        seen[category] = seen.get(category, 0) + 1
        prompt = row.get("prompt", row.get("caption"))
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("evaluation prompt missing")
        identity = row.get("id") or "pexels-" + row["image_sha256"]
        if Path(identity).name != identity:
            raise ValueError("unsafe evaluation image ID")
        chosen.append({"id": identity, "prompt": prompt, "category": category})
    if args.limit:
        chosen = chosen[:args.limit]
    if len({row["id"] for row in chosen}) != len(chosen):
        raise ValueError("duplicate evaluation IDs")
    protocol = {"pipeline": args.pipeline, "student": args.student, "seed": args.seed,
                "height": 512, "width": 512, "steps": 20, "guidance_scale": 4.0,
                "records_hash": hashlib.sha256(args.records.read_bytes()).hexdigest(),
                "ids": [row["id"] for row in chosen]}
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            raise ValueError("generation protocol mismatch")
    else:
        if any(args.out.iterdir()):
            raise ValueError("generation directory lacks ownership manifest")
        with manifest.open("x") as stream:
            json.dump(protocol, stream, indent=2)
    import torch
    from ecflux.generation import T2IGenerator
    generator = T2IGenerator(args.pipeline, args.student, device="cuda", dtype=torch.bfloat16)
    generated = []
    for index, row in enumerate(chosen):
        image = args.out / (row["id"] + ".png")
        if not image.is_file():
            images = generator([row["prompt"]], height=512, width=512, steps=20,
                               guidance_scale=4.0, seed=args.seed)
            temporary = image.with_suffix(".tmp.png")
            images[0].save(temporary)
            temporary.replace(image)
        generated.append({**row, "image": str(image.resolve()), "seed": args.seed})
        if index % 16 == 0:
            print(f"generated={index + 1}/{len(chosen)}", flush=True)
    temporary = args.out / "images.jsonl.tmp"
    with temporary.open("w") as stream:
        for row in generated:
            stream.write(json.dumps(row) + "\n")
    temporary.replace(args.out / "images.jsonl")
    print(f"generated={len(chosen)}/{len(chosen)} complete", flush=True)

if __name__ == "__main__":
    main()

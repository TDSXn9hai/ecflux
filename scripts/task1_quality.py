"""Generate fixed calibration images and score HPS; composition is a separate adapter."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pipeline", "student", "pexels", "composition", "out", "repo-root", "eval-python"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--counting-policy", choices=("legacy", "target_only_v2"), default="legacy")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00")).timestamp()
    def remaining():
        seconds = deadline - time.time()
        if seconds <= 0:
            raise TimeoutError("quality deadline reached")
        return seconds
    checkpoint = Path(args.student) / "model.safetensors"
    hps_checkpoint = Path(os.environ["HPSV2_CHECKPOINT"])
    protocol = {"checkpoint_sha256": sha(checkpoint), "pexels_sha256": sha(args.pexels),
                "composition_sha256": sha(args.composition), "hps_sha256": sha(hps_checkpoint),
                "seed": args.seed, "height": 512, "width": 512, "steps": 20, "CFG": 4.,
                "counting_policy": args.counting_policy,
                "quality_code_sha256": sha(__file__), "composition_code_sha256": sha("scripts/task1_composition.py"),
                "generate_code_sha256": sha("scripts/task1_generate.py"),
                "generation_code_sha256": sha("ecflux/generation.py"),
                "flux_code_sha256": sha("ecflux/flux_utils.py"),
                "scoring_code_sha256": sha("ecflux/metrics.py"),
                "detector_sha256": sha(Path(args.repo_root) / "weights/benchmark_eval/Unified_learned_OCIM_R50_6x+2x.pth"),
                "blip_sha256": sha(Path(args.repo_root) / "weights/benchmark_eval/model_base_vqa_capfilt_large.pth")}
    identity = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    manifest = out / "quality_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            raise ValueError("quality protocol/model identity mismatch")
    else:
        if any(out.iterdir()):
            raise ValueError("unowned existing evaluation directory")
        with manifest.open("x") as stream:
            json.dump(protocol, stream, indent=2)
    if (out / "quality.json").exists():
        if json.loads((out / "quality.json").read_text())["protocol_sha256"] != identity:
            raise ValueError("final quality identity mismatch")
        return
    source_rows = [json.loads(line) for line in Path(args.pexels).open()]
    rows = [{"id": "pexels-" + row["image_sha256"], "prompt": row["caption"], "category": "pexels"}
            for row in source_rows]
    composition = [json.loads(line) for line in Path(args.composition).open()]
    composition_ids = {row["id"] for row in composition}
    rows += composition
    input_file = out / "prompts.jsonl"
    content = "".join(json.dumps(row) + "\n" for row in rows)
    if input_file.exists() and input_file.read_text() != content:
        raise ValueError("quality evaluation prompt protocol changed")
    if not input_file.exists():
        input_file.write_text(content)
    subprocess.run([sys.executable, "scripts/task1_generate.py", "--pipeline", args.pipeline,
                    "--student", args.student, "--records", str(input_file), "--out", str(out / "images"),
                    "--seed", str(args.seed)], check=True, timeout=remaining())
    generated = [json.loads(line) for line in (out / "images/images.jsonl").open()]
    hps_file = out / "hps.json"
    if not hps_file.exists():
        from PIL import Image
        from ecflux.metrics import HPSv2Scorer
        scorer = HPSv2Scorer(device="cuda", batch_size=16)
        scores = []
        for start in range(0, len(generated), 16):
            remaining()
            chunk = generated[start:start + 16]
            images = []
            for row in chunk:
                with Image.open(row["image"]) as image:
                    images.append(image.convert("RGB"))
            values = scorer(images, [row["prompt"] for row in chunk])
            scores.extend({**row, "hps": value} for row, value in zip(chunk, values))
        hps_file.write_text(json.dumps({"H": sum(row["hps"] for row in scores if row["category"] == "pexels") /
                                     sum(row["category"] == "pexels" for row in scores), "records": scores}, indent=2))
    composition_index = out / "composition_images.jsonl"
    if not composition_index.exists():
        composition_index.write_text("".join(json.dumps(row) + "\n" for row in generated if row["id"] in composition_ids))
    result = out / "composition.json"
    if not result.exists():
        subprocess.run([args.eval_python, "scripts/task1_composition.py", "--repo-root", args.repo_root,
                        "--prompts", args.composition, "--image-index", str(composition_index),
                        "--out", str(result), "--counting-policy", args.counting_policy], check=True, timeout=remaining())
    hps = json.loads(hps_file.read_text())
    comp = json.loads(result.read_text())
    (out / "quality.json").write_text(json.dumps({"H": hps["H"], "C": comp["C"],
                                                "categories": comp["categories"],
                                                "seed": args.seed, "student": args.student,
                                                "protocol_sha256": identity,
                                                "metric_note": comp["provenance"]["note"]}, indent=2))
    print(f"quality_complete H={hps['H']:.6f} C={comp['C']:.6f}", flush=True)

if __name__ == "__main__":
    main()

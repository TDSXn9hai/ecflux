"""Operational detector/VQA composition proxy, not official GenEval or human truth."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

def canonical(label):
    return "bird" if label == "wild bird" else label

def iou(a, b):
    area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
    overlap = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    union = area(a) + area(b) - overlap
    return overlap / union if union > 0 else 0

def retained(detections):
    kept = []
    for detection in sorted(detections, key=lambda d: d["score"], reverse=True):
        if detection["score"] >= 0.5 and not any(canonical(detection["label"]) == canonical(k["label"])
                                               and iou(detection["box"], k["box"]) >= 0.5 for k in kept):
            kept.append(detection)
    return kept

def check_composition(meta, detections, color_yes, *, counting_policy="legacy"):
    """v2 counts requested labels only; it does NOT verify absence of other objects."""
    if counting_policy not in ("legacy", "target_only_v2"):
        raise ValueError("unknown counting policy")
    objects = meta["objects"]
    if not objects or any(type(n) is not int or n < 1 for n in objects.values()):
        raise ValueError("objects need positive exact counts")
    kept = retained(detections)
    if counting_policy == "legacy" and "no other objects" in meta.get("prompt", "").casefold():
        if any(canonical(d["label"]) not in {canonical(o) for o in objects} for d in kept):
            return False
    groups = {obj: [d["box"] for d in kept if canonical(d["label"]) == canonical(obj)]
              for obj in objects}
    if any(len(groups[obj]) != count for obj, count in objects.items()):
        return False
    if meta.get("relation"):
        a, rule, b = meta["relation"]
        axis, sign = {"left of": (0, -1), "right of": (0, 1), "above": (1, -1), "below": (1, 1)}[rule]
        if not all(sign * ((x[axis] + x[axis + 2]) - (y[axis] + y[axis + 2])) > 0
                   for x in groups[a] for y in groups[b]):
            return False
    for obj in meta.get("colors", {}):
        if not math.isfinite(float(color_yes.get(obj, -1))) or not 0.5 <= float(color_yes.get(obj, -1)) <= 1:
            return False
    return True

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()

def read_rows(path):
    rows = [json.loads(line) for line in path.open()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate image/prompt IDs")
    return rows

def load_color_model(root, weight, device):
    from transformers import BertTokenizer
    sys.path.insert(0, str(root))
    from models import blip
    cache = Path(__file__).resolve().parents[1] / ".task1-eval-hf/hub/models--bert-base-uncased/snapshots"
    snapshots = [p for p in cache.glob("*") if (p / "vocab.txt").is_file()]
    if len(snapshots) != 1:
        raise ValueError("one fixed local BERT tokenizer required")
    def tokenizer():
        result = BertTokenizer.from_pretrained(str(snapshots[0]), local_files_only=True)
        result.add_special_tokens({"bos_token": "[DEC]", "additional_special_tokens": ["[ENC]"]})
        result.enc_token_id = result.additional_special_tokens_ids[0]
        return result
    blip.init_tokenizer = tokenizer
    from models import blip_vqa
    blip_vqa.init_tokenizer = tokenizer
    import yaml
    cfg = yaml.safe_load((root / "configs/vqa.yaml").read_text())
    model = blip_vqa.BLIP_VQA(med_config=str(root / "configs/med_config.json"),
                              image_size=cfg["image_size"], vit=cfg["vit"])
    model, message = blip.load_checkpoint(model, str(weight))
    print(f"BLIP missing={len(message.missing_keys)} unexpected={len(message.unexpected_keys)}", flush=True)
    if message.missing_keys:
        raise ValueError("incomplete BLIP model checkpoint")
    return model.to(device).eval()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo-root", "prompts", "image-index", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--counting-policy", choices=("legacy", "target_only_v2"), default="legacy")
    parser.add_argument("--allow-subset", action="store_true", help="explicit evaluator probe only")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.out.exists():
        raise FileExistsError("evaluation output exists")
    prompts, images = read_rows(args.prompts), read_rows(args.image_index)
    metas = {r["id"]: r for r in prompts}
    if not args.allow_subset and {r["id"] for r in images} != set(metas):
        raise ValueError("evaluation image IDs do not match prompt manifest")
    if args.allow_subset and not {r["id"] for r in images} <= set(metas):
        raise ValueError("probe image IDs outside prompt manifest")
    for row in images:
        if row["prompt"] != metas[row["id"]]["prompt"] or not Path(row["image"]).is_file():
            raise ValueError("image/prompt identity mismatch")
    import numpy as np
    import torch
    from PIL import Image
    if not hasattr(Image, "LINEAR"):
        Image.LINEAR = Image.Resampling.BILINEAR
    if not hasattr(Image, "CUBIC"):
        Image.CUBIC = Image.Resampling.BICUBIC
    from torchvision import transforms as T
    base = args.repo_root / "data/benchmarks/T2I-CompBench"
    uni, vqa = base / "UniDet_eval", base / "BLIPvqa_eval"
    weight = args.repo_root / "weights/benchmark_eval/Unified_learned_OCIM_R50_6x+2x.pth"
    sys.path.insert(0, str(uni))
    import experts.obj_detection.unidet
    from experts.obj_detection.utils import setup_cfg
    from detectron2.engine.defaults import DefaultPredictor
    cfg = setup_cfg(SimpleNamespace(config_file=str(uni / "experts/obj_detection/configs/Unified_learned_OCIM_R50_6x+2x.yaml"),
                    opts=["MODEL.WEIGHTS", str(weight), "MODEL.DEVICE", args.device], confidence_threshold=.5))
    cfg.defrost()
    cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST = 479, 480
    cfg.MULTI_DATASET.UNIFIED_LABEL_FILE = str(uni / cfg.MULTI_DATASET.UNIFIED_LABEL_FILE)
    cfg.MODEL.ROI_BOX_HEAD.HIERARCHY_PATH = str(uni / cfg.MODEL.ROI_BOX_HEAD.HIERARCHY_PATH)
    cfg.MODEL.ROI_BOX_HEAD.CAT_FREQ_PATH = str(uni / cfg.MODEL.ROI_BOX_HEAD.CAT_FREQ_PATH)
    cfg.freeze()
    labels = torch.load(uni / "dataset/detection_features.pt", map_location="cpu")["labels"]
    predictor, color_model, results = DefaultPredictor(cfg), None, []
    transform = T.Compose([T.Resize((480, 480), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(),
                           T.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))])
    with torch.inference_mode():
        for row in images:
            meta = metas[row["id"]]
            with Image.open(row["image"]) as raw:
                image = raw.convert("RGB")
            instances = predictor(np.asarray(image)[:, :, ::-1].copy())["instances"].to("cpu")
            detections = [{"label": labels[c], "box": box, "score": score} for c, box, score in
                          zip(instances.pred_classes.tolist(), instances.pred_boxes.tensor.tolist(), instances.scores.tolist())]
            yes = {}
            if meta.get("colors"):
                if color_model is None:
                    color_model = load_color_model(vqa, args.repo_root / "weights/benchmark_eval/model_base_vqa_capfilt_large.pth", args.device)
                objects = list(meta["colors"])
                questions = [f"Is the {obj} {meta['colors'][obj]}?" for obj in objects]
                tensors = transform(image).unsqueeze(0).repeat(len(questions), 1, 1, 1).to(args.device)
                probabilities = color_model(tensors, questions, train=False, inference="vqa_prob")
                yes = dict(zip(objects, map(float, probabilities)))
            correct = check_composition(meta, detections, yes, counting_policy=args.counting_policy)
            results.append({"id": row["id"], "category": meta["category"], "correct": correct,
                            "detections": detections, "color_yes": yes})
            print(f"evaluated={len(results)}/{len(images)}", flush=True)
    categories = {c: sum(r["correct"] for r in results if r["category"] == c) /
                  sum(r["category"] == c for r in results) for c in {r["category"] for r in results}}
    output = {"metric": "operational_composition_correctness", "categories": categories,
              "C": sum(categories.values()) / len(categories), "results": results, "probe": args.allow_subset,
              "provenance": {"detector_sha256": sha(weight), "detector_threshold": .5, "nms_iou": .5,
                             "blip_sha256": sha(args.repo_root / "weights/benchmark_eval/model_base_vqa_capfilt_large.pth"),
                             "code_sha256": sha(__file__),
                             "vqa_yes_threshold": .5, "geometric_rule": "strict box-center ordering",
                             "prompt_sha256": sha(args.prompts), "image_index_sha256": sha(args.image_index),
                             "counting_policy": args.counting_policy,
                             "note": "Detector and VQA proxy, not official GenEval or human ground truth. target_only_v2 does not verify 'no other objects'."}}
    with args.out.open("x") as stream:
        json.dump(output, stream, indent=2)

if __name__ == "__main__":
    main()

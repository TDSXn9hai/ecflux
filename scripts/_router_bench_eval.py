"""Local T2I-CompBench commands and checks on their native output formats."""

import json
import math
import os
import re
import shutil
import subprocess
from ctypes import c_float
from pathlib import Path
from statistics import mean
from typing import NamedTuple

from scripts import score_router_pairs as bridge
from scripts.aggregate_router_complex_pilot import COMPONENT_FILES, complex_score

ROOT = bridge.ROOT
BENCH = ROOT / "data/benchmarks/T2I-CompBench"
DATA = BENCH / "examples/dataset"
PYTHON = ROOT / ".venv-eval/bin/python"
WEIGHTS = ROOT / "weights"
ATOL = 1e-10  # All six scripts average the serialized answers, including BLIP's four decimals.


class Evaluator(NamedTuple):
    script: str
    result: str
    summary: str
    prefix: str


EVALUATORS = {
    "attribute": Evaluator("BLIPvqa_eval/BLIP_vqa.py", COMPONENT_FILES["attribute"],
                           "blip_vqa_score.txt", "BLIP-VQA score:"),
    "spatial": Evaluator("UniDet_eval/2D_spatial_eval.py", COMPONENT_FILES["spatial"],
                         "avg_score.txt", "score avg:"),
    "action": Evaluator("CLIPScore_eval/CLIP_similarity.py", COMPONENT_FILES["action"],
                        "score_avg.txt", "score avg:"),
    "numeracy": Evaluator("UniDet_eval/numeracy_eval.py", "annotation_num/vqa_result.json",
                          "score.txt", "total:"),
    "3d_spatial": Evaluator("UniDet_eval/3D_spatial_eval.py",
                            "labels/annotation_obj_detection_3d/vqa_result.json",
                            "avg_result.txt", "avg score is "),
    "complex": Evaluator("3_in_1_eval/3_in_1.py", "annotation_3_in_1/vqa_result.json",
                         "vqa_score.txt", "score avg:"),
}
TASKS = {
    "color": ("attribute",), "shape": ("attribute",), "texture": ("attribute",),
    "spatial": ("spatial",), "non_spatial": ("action",),
    "numeracy": ("numeracy",), "3d_spatial": ("3d_spatial",),
    "complex": (*COMPONENT_FILES, "complex"),
}


def fingerprints(names, source):
    from ecflux.router.pairs import sha256_file

    if not PYTHON.is_file():
        raise ValueError(f"missing evaluation environment: {PYTHON}")
    paths = [BENCH / EVALUATORS[name].script for name in names]
    paths.append(ROOT / "requirements.eval.lock.txt")
    weights = []
    expert = BENCH / "UniDet_eval/experts"
    if "attribute" in names:
        config = BENCH / "BLIPvqa_eval/configs/vqa.yaml"
        paths.extend([config, BENCH / "BLIPvqa_eval/BLIP/train_vqa_func.py",
                      BENCH / "BLIPvqa_eval/models/blip_vqa.py"])
        model = WEIGHTS / "benchmark_eval/model_base_vqa_capfilt_large.pth"
        if str(model) not in config.read_text(encoding="utf-8"):
            raise ValueError(f"{config}: expected local BLIP weights {model}")
        weights.append(model)
    if "action" in names:
        paths.append(BENCH / "CLIPScore_eval/clip/clip.py")
        weights.append(WEIGHTS / "clip_cache/ViT-B-32.pt")
    if "complex" in names:
        paths.extend(DATA / f"complex_{source}_{group}.txt"
                     for group in ("spatial", "action", "spatialaction"))
    if "numeracy" in names:
        paths.append(DATA / "new_objects.txt")
    if set(names).intersection(("spatial", "numeracy", "3d_spatial")):
        suffix = "_3d" if "3d_spatial" in names else ""
        paths.extend([expert / f"model_bank{suffix}.py", expert / f"obj_detection/generate_dataset{suffix}.py",
                      BENCH / "UniDet_eval/dataset/detection_features.pt"])
        backbone = "RS200" if "spatial" in names else "R50"
        weights.append(expert / f"expert_weights/Unified_learned_OCIM_{backbone}_6x+2x.pth")
        if suffix:
            weights.append(expert / "expert_weights/dpt_hybrid-midas-501f0c75.pt")
    hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in paths}
    receipt = (WEIGHTS / "MODEL_SHA256SUMS").read_text(encoding="utf-8").splitlines()
    expected = {line.split(maxsplit=1)[1]: line.split()[0] for line in receipt if line.strip()}
    for path in weights:
        digest = sha256_file(path)
        if digest != expected.get("benchmark_eval/" + path.name):
            raise ValueError(f"evaluation weight SHA256 mismatch: {path}")
        hashes[str(path.relative_to(ROOT))] = digest
    return hashes


def prepare_complex(directory, mapping, components, source, seeds):
    """Feed the official positional reducer a canonical, prompt-major copy."""
    for name, filename in COMPONENT_FILES.items():
        path = directory / filename
        path.parent.mkdir(parents=True)
        rows = [components[name][qid][1] for qid in range(len(mapping))]
        path.write_text(bridge._json(rows), encoding="utf-8")
    dataset = directory / "dataset"
    dataset.mkdir()
    for group in ("spatial", "action"):
        shutil.copyfile(DATA / f"complex_{source}_{group}.txt", dataset / f"complex_val_{group}.txt")
    prompts = []
    for start in range(0, len(mapping), len(seeds)):
        block = [mapping[q] for q in range(start, start + len(seeds))]
        if [r["seed"] for r in block] != seeds or len({r["prompt_id"] for r in block}) != 1:
            raise ValueError(f"invalid prompt/seed order at question_id {start}")
        prompts.append(block[0]["prompt"])
    (dataset / "complex_val.txt").write_text("\n".join(prompts) + "\n", encoding="utf-8")
    # The local snapshot may predate install.sh's T2I_NUM_PER_PROMPT patch.
    original = BENCH / EVALUATORS["complex"].script
    code = original.read_text(encoding="utf-8")
    if "T2I_NUM_PER_PROMPT" not in code:
        code, count = re.subn(r"(?m)^([ \t]*num\s*=\s*)10\b", rf"\g<1>{len(seeds)}", code)
        if count != 1:
            raise ValueError(f"{original}: could not set images per prompt")
    (directory / original.name).write_text(code, encoding="utf-8")


def command(name, category, directory):
    script = BENCH / EVALUATORS[name].script
    args = [str(PYTHON), "-B", "-u"]
    if name == "complex":
        return directory, args + [script.name, "--outpath", str(directory),
                                  "--data_path", str(directory / "dataset")]
    if name in ("spatial", "3d_spatial"):
        # UniDet loads the same spaCy model inside its per-image loop.
        args += ["-c", "import functools,runpy,spacy,sys\n"
                 "spacy.load = functools.lru_cache(maxsize=1)(spacy.load)\n"
                 "sys.argv.pop(0)\nrunpy.run_path(sys.argv[0], run_name='__main__')"]
    args.append(script.name)
    if name == "attribute":
        args += ["--out_dir", f"{directory}/"]
    else:
        # 3D derives the depth directory from the last slash-delimited component.
        args += ["--outpath", str(directory) if name == "3d_spatial" else f"{directory}/"]
        if category == "complex":
            args += ["--complex", "True"]
    return script.parent, args


def execute(name, category, directory, seeds):
    cwd, args = command(name, category, directory)
    env = os.environ.copy()
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        env.pop(key, None)
    env.update(HF_HOME=str(WEIGHTS / "hf_home"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TORCH_HOME=str(directory / "torch"), ECFLUX_CLIP_CACHE=str(WEIGHTS / "clip_cache"),
               T2I_NUM_PER_PROMPT=str(len(seeds)), CUDA_MODULE_LOADING="LAZY",
               MPLCONFIGDIR=str(directory / "mpl"), PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(str(ROOT / ".wheels" / pkg)
                                          for pkg in ("detectron2", "mmdetection")))
    if name == "complex":
        env["CUDA_VISIBLE_DEVICES"] = ""
    log = directory / "eval.log"
    with log.open("x", encoding="utf-8") as stream:
        print(bridge._json({"cwd": str(cwd), "argv": args, "gpu": env.get("CUDA_VISIBLE_DEVICES")}),
              file=stream, flush=True)
        result = subprocess.run(args, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} exited with {result.returncode}, see {log}")


def _check_images(path, mapping, *, ordered):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != len(mapping):
        raise ValueError(f"{path}: wrong image count")
    seen = set()
    for pos, row in enumerate(rows):
        qid = row.get("question_id") if isinstance(row, dict) else None
        if (type(qid) is not int or qid not in mapping or qid in seen
                or (ordered and pos != qid) or not isinstance(row.get("image"), str)
                or Path(row["image"]).name != Path(mapping[qid]["sample_path"]).name):
            raise ValueError(f"{path}: image/question_id mismatch at {pos}")
        seen.add(qid)
    return rows


def _check_value(actual, expected, location):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=ATOL):
        raise ValueError(f"{location}: expected {expected}, found {actual}")


def verify(name, directory, mapping):
    spec = EVALUATORS[name]
    result = directory / spec.result
    scores = bridge._scores_by_id(result, mapping)
    values = [score for score, _ in scores.values()]
    if name == "spatial":
        _check_images(result.with_name("mapping.json"), mapping, ordered=False)
    elif name == "attribute":
        # BLIP internally multiplies the eight arrays by position, before export.
        products = [1.0] * len(mapping)
        for n in range(1, 9):
            root = directory / f"annotation{n}_blip"
            questions = _check_images(root / "vqa_test.json", mapping, ordered=True)
            answers = root / "VQA/result/vqa_result.json"
            phrase_scores = bridge._scores_by_id(answers, mapping)
            if list(phrase_scores) != list(range(len(mapping))):
                raise ValueError(f"{answers}: BLIP question_id order mismatch")
            for qid, question in enumerate(questions):
                if not isinstance(question.get("question"), str):
                    raise ValueError(f"{root}: missing BLIP question for question_id {qid}")
                if question["question"]:
                    # Match assignments and in-place multiplication on a torch.float32 tensor.
                    value = c_float(phrase_scores[qid][0]).value
                    products[qid] = c_float(products[qid] * value).value
        for qid, product in enumerate(products):
            _check_value(scores[qid][0], float(f"{product:.4f}"), f"{result}: BLIP question_id {qid}")
    path = result.with_name(spec.summary)
    text = path.read_text(encoding="utf-8").strip()
    if name == "numeracy":
        match = re.fullmatch(r"total:(\S+) num:(\d+) avg:(\S+)", text)
        if not match or int(match[2]) != len(mapping):
            raise ValueError(f"{path}: invalid numeracy count or summary: {text!r}")
        _check_value(float(match[1]), math.fsum(values), path)
        reported = float(match[3])
    elif text.startswith(spec.prefix):
        reported = float(text[len(spec.prefix):])
    else:
        raise ValueError(f"{path}: invalid summary: {text!r}")
    calculated = mean(values)
    _check_value(reported, calculated, path)
    return scores, {"n_images": len(values), "official_mean": reported, "mean_score": calculated,
                    "abs_error": abs(reported - calculated), "atol": ATOL,
                    "result_path": str(result), "summary_path": str(path)}


def check_complex(groups, components):
    for qid, group in groups.items():
        expected = complex_score(group, **{k: components[k][qid][0] for k in COMPONENT_FILES})
        _check_value(components["complex"][qid][0], expected, f"complex question_id {qid}")

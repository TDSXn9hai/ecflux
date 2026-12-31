"""Build a CPU-only inventory. SHA256SUMS uses paths relative to the repository.

Only the two historical models and four pruning starts are opened. For training
finals stage7_audit.check_training checked both the model hash and equality of
every tensor shape to the starting model. Pending rows have no accepted model
hash or parameter count and are excluded from SHA256SUMS.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from safetensors import safe_open


ROOT = Path(__file__).resolve().parents[1]
STAGE7 = Path("outputs/stage7_20261228")
PRUNING = STAGE7 / "pruning/full/s681_m4"
ARMS = ("P", "D", "F", "P31")
HISTORY = Path("weights/hf_models/ecflux")
STUDENT = Path("outputs/stage5_apra/main/pruned")
MODEL = "model.safetensors"
SPEC = "prune_spec.json"
FIELDS = ("name", "kind", "path", "prune_source", "prune_seed", "prune_steps",
          "train_seed", "train_steps", "teacher", "mixed", "dit_params",
          "model_verification", "model_sha256", "prune_spec_sha256")


def read_json(path):
    return json.loads(path.read_bytes())


def model_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def dit_params(path):
    with safe_open(path, framework="np") as tensors:
        return sum(math.prod(tensors.get_slice(k).get_shape()) for k in tensors.keys())


def inference_files(folder):
    model, spec = folder / MODEL, folder / SPEC
    for path in (model, spec):
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"expected a regular inference file at {path}")
    raw = spec.read_bytes()
    structure = json.loads(raw)
    extra = structure.pop("extra", {})
    return model, hashlib.sha256(raw).hexdigest(), structure, extra


def training_fields(config):
    losses = config["distill"]
    uses_teacher = any(losses[f"use_{k}"] and losses[f"lambda_{k}"] > 0
                       for k in ("vel", "hid", "attn"))
    teacher = Path(config["paths"]["teacher_pipeline"]).name if uses_teacher else "none"
    mixed = config["data"].get("fixed_mix_seed") is not None
    return dict(train_seed=config["seed"], train_steps=config["train"]["max_steps"],
                teacher=teacher, mixed=str(mixed).lower())


def references(root):
    sums = {}
    for line in (root / "weights/MODEL_SHA256SUMS").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        path = Path("weights") / filename
        if path in sums and sums[path] != digest:
            raise ValueError(f"conflicting checksums for {path}")
        sums[path] = digest

    rows, structures = {}, {}
    for name, dirname in (("pruned", "stage5_main_pruned"), ("full", "stage5_main_long")):
        path = HISTORY / dirname
        model, spec_hash, structure, extra = inference_files(root / path)
        model_hash = model_sha256(model)
        if sums.get(path / MODEL) != model_hash or sums.get(path / SPEC) != spec_hash:
            raise ValueError(f"{name}: mismatch with weights/MODEL_SHA256SUMS")
        params = dit_params(model)
        if name == "pruned":
            # The bundled run_config describes a later distillation, not pruning.
            history = extra["history"]
            if history["params_final"] != params:
                raise ValueError("pruned: inconsistent parameter count")
            fields = dict(prune_steps=history["trained_steps"], teacher="none")
            structures[name] = structure
        else:
            config_path = path / "run_config.json"
            raw = (root / config_path).read_bytes()
            if sums.get(config_path) != hashlib.sha256(raw).hexdigest():
                raise ValueError(f"{name}: unverified training configuration")
            config = json.loads(raw)["config"]
            if (Path(config["student"]) != STUDENT or structure != structures["pruned"]
                    or params != rows["pruned"]["dit_params"]):
                raise ValueError("full: inconsistent pruning source")
            fields = dict(prune_steps=rows["pruned"]["prune_steps"], **training_fields(config))
        rows[name] = dict(name=name, kind="historical", path=path.as_posix(), prune_source="pruned",
                          dit_params=params, model_verification="MODEL_SHA256SUMS",
                          model_sha256=model_hash, prune_spec_sha256=spec_hash, **fields)

    for arm in ARMS:
        folder = PRUNING / arm
        receipt = read_json(root / folder / "complete.json")
        if (receipt["arm"] != arm or receipt["smoke"] is not False or receipt["seed"] != 681
                or receipt["attempted_steps"] != 12000):
            raise ValueError(f"{arm}: inconsistent pruning receipt")
        path = folder / "final"
        model, spec_hash, structure, extra = inference_files(root / path)
        params = dit_params(model)
        steps = receipt["trained_steps"]
        if (params != receipt["params_final"] or steps != extra["history"]["trained_steps"]
                or not 0 < steps <= receipt["attempted_steps"]):
            raise ValueError(f"{arm}: inconsistent pruning parameters or steps")
        name = f"prune_{arm}"
        structures[name] = structure
        rows[name] = dict(name=name, kind="stage7_pruned", path=path.as_posix(), prune_source=name,
                          prune_seed=receipt["seed"], prune_steps=steps, teacher="none", mixed="false",
                          dit_params=params, model_verification="computed",
                          model_sha256=model_sha256(model), prune_spec_sha256=spec_hash)
    return rows, structures


def training_row(root, mark, audit, audit_time, sources, structures):
    run = mark.parent
    name = run.name
    meta = read_json(mark)
    config = read_json(run / "run_config.json")["config"]
    fields = training_fields(config)
    seed, steps = fields["train_seed"], fields["train_steps"]
    arm, suffix = name.rsplit("_s", 1)
    if (suffix != f"{seed}_{steps}" or arm.endswith("_mix") != (fields["mixed"] == "true")
            or not re.search(rf"\bstep={steps - 1}\b", meta["last_step"])
            or not re.fullmatch("[0-9a-f]{64}", meta["sha256"])):
        raise ValueError(f"{name}: inconsistent completion or training configuration")

    record = audit.get(name)
    if record is not None and (record["sha256"] != meta["sha256"] or record["seed"] != seed
                               or record["max_step"] != steps):
        raise ValueError(f"{name}: audit_hash.json disagrees with complete.json or run_config.json")
    verified = record is not None and record.get("hash_rechecked") is True
    source_name = {f"cap{key.lower()}": f"prune_{key}" for key in ARMS}.get(arm.removesuffix("_mix"), "pruned")
    source = sources[source_name]
    expected = STUDENT if source_name == "pruned" else Path(source["path"])
    if root / config["student"] != root / expected:
        raise ValueError(f"{name}: unexpected student")
    if source_name != "pruned":
        protocol = read_json(run / "protocol.json")
        if (protocol["source_sha256"] != source["model_sha256"]
                or protocol["spec_sha256"] != source["prune_spec_sha256"]):
            raise ValueError(f"{name}: pruning source disagrees with protocol.json")

    final = run / "final"
    model, spec_hash, structure, _ = inference_files(final)
    # stat only. The shape comparison and full-file hash belong to the audit.
    stat = model.stat()
    if structure != structures[source_name] or stat.st_size != (root / source["path"] / MODEL).stat().st_size:
        raise ValueError(f"{name}: incompatible final checkpoint")
    if verified and stat.st_mtime_ns > audit_time:
        raise ValueError(f"{name}: model changed after audit_hash.json")
    return dict(name=name, kind="stage7_train", path=final.relative_to(root).as_posix(),
                prune_source=source_name, prune_seed=source.get("prune_seed"),
                prune_steps=source["prune_steps"], **fields,
                dit_params=source["dit_params"] if verified else None,
                model_verification="audit_hash.json" if verified else "pending_audit",
                model_sha256=meta["sha256"] if verified else None, prune_spec_sha256=spec_hash)


def completed(stage):
    return sorted(p for p in (stage / "train").glob("*/complete.json")
                  if not p.parent.name.startswith(".") and not p.parent.is_symlink())


def generate(root, out, require_count=None):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"choose a new output directory: {out}")
    stage = root / STAGE7
    audit_path = stage / "audit_hash.json"
    audit_time = audit_path.stat().st_mtime_ns
    audit = read_json(audit_path)["train"]
    marks = completed(stage)
    pending = [p.parent.name for p in marks if audit.get(p.parent.name, {}).get("hash_rechecked") is not True]
    if require_count is not None and (len(marks) != require_count or pending):
        raise ValueError(f"expected {require_count} verified stage7 train finals, "
                         f"found {len(marks)} completed, {len(pending)} pending audit")

    sources, structures = references(root)
    rows = list(sources.values())
    rows.extend(training_row(root, mark, audit, audit_time, sources, structures) for mark in marks)
    if audit_path.stat().st_mtime_ns != audit_time or completed(stage) != marks:
        raise ValueError("audit or completed training set changed during inventory, retry")

    out.mkdir(parents=True)
    with (out / "checkpoints.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (out / "SHA256SUMS").open("x", encoding="utf-8") as stream:
        for row in rows:
            if row["model_sha256"]:
                stream.write(f"{row['model_sha256']}  {row['path']}/{MODEL}\n")
                stream.write(f"{row['prune_spec_sha256']}  {row['path']}/{SPEC}\n")
    if pending:
        print("Pending audit (excluded from SHA256SUMS):", ", ".join(pending))
    print(f"{out}: {len(rows)} rows, {len(sources)} references/starts, "
          f"{len(marks) - len(pending)}/{len(marks)} stage7 train finals verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for checkpoints.csv and SHA256SUMS")
    parser.add_argument("--require-count", type=int, help="exact number of completed and audited stage7 train finals")
    args = parser.parse_args()
    try:
        generate(ROOT, args.out, args.require_count)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

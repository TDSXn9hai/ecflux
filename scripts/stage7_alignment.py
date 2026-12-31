"""Paired, per-image BF16 alignment on the stage 7 HPS holdout.

Run from the repository root, e.g.
  .venv/bin/python scripts/stage7_alignment.py --teacher 9 --models pruned full --limit 4
"""

import argparse
from contextlib import ExitStack
import fcntl
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import time

import torch

root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)

from ecflux.distill.losses import velocity_loss
from ecflux.distill.relations import hidden_relation_loss, spatial_attention_loss
from ecflux.distill.trainer import DEFAULT_STUDENT_HIDDEN, auto_teacher_layers, model_depth
from ecflux.flux_utils import fm_forward, load_transformer, pack_latents, prepare_fm_batch, prepare_text_ids
from ecflux.hooks import FeatureRecorder, block_map
from scripts.stage7_images import CHECKPOINTS
from scripts.stage7_train import OUT, ROOT, STOP

N, SEED = 200, 740000
TIMES = (0.2, 0.5, 0.8)
HIDDEN = tuple(DEFAULT_STUDENT_HIDDEN)
ATTN, STRIDE = (0, 1), 2
DTYPE = torch.bfloat16
SOURCE = ROOT / "data/composition_followup/hps_holdout.jsonl"
CACHE = ROOT / "data/cache/stage7_H"
SHAPES = {"latents": (128, 32, 32), "prompt_embeds": (512, 7680),
          "teacher_prompt_embeds": (512, 12288), "txt_mask": (512,)}


def check_time():
    if time.time() >= STOP:
        raise TimeoutError("stage 7 alignment cutoff reached")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            check_time()
            h.update(chunk)
    return h.hexdigest()


def cache_path(index):
    return CACHE / f"{index // 1000:05}" / f"{index:08}.pt"


def holdout(limit):
    check_time()
    source_sha = digest(SOURCE)
    rows = [json.loads(line) for line in SOURCE.read_text().splitlines()]
    images = {r["image_sha256"] for r in rows}
    if (len(rows) != N or len(images) != N or any(not re.fullmatch("[0-9a-f]{64}", s) for s in images)
            or any(not r["caption"].strip() for r in rows)):
        raise ValueError("invalid or duplicate holdout images")
    with SOURCE.with_name("train_A.jsonl").open() as train:
        if any(json.loads(line)["image_sha256"] in images for line in train):
            raise ValueError("holdout overlaps train_A")
    if (CACHE / "source.sha256").read_text().strip() != source_sha:
        raise ValueError("cache source mismatch")
    receipts = set(CACHE.glob("shard-*-of-*.json"))
    count = len(receipts)
    if not count or receipts != {CACHE / f"shard-{i}-of-{count}.json" for i in range(count)}:
        raise ValueError("missing or inconsistent cache shards")
    for i in range(count):
        receipt = json.loads((CACHE / f"shard-{i}-of-{count}.json").read_text())
        if receipt["source_sha256"] != source_sha or receipt["n"] != len(range(i, N, count)):
            raise ValueError(f"invalid cache receipt for shard {i}")
    if set(CACHE.rglob("*.pt")) != {cache_path(i) for i in range(N)}:
        raise ValueError("incomplete or unexpected cache index")
    rows = rows[:limit]
    for i, row in enumerate(rows):
        row["cache_sha256"] = digest(cache_path(i))
    return source_sha, rows


def read_sample(i, row):
    path = cache_path(i)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["cache_sha256"]:
        raise ValueError(f"cache changed during evaluation at {path}")
    sample = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if sample.get("sample_index") != i or sample.get("caption") != row["caption"]:
        raise ValueError(f"mismatched index or caption at {path}")
    for key, shape in SHAPES.items():
        x = sample.get(key)
        if (not torch.is_tensor(x) or x.shape != shape or (key != "txt_mask" and not x.is_floating_point())
                or not torch.isfinite(x).all()):
            raise ValueError(f"invalid {key} at {path}")
    mask = sample["txt_mask"]
    length = int(mask.sum())
    if length <= 12 or not torch.equal(mask, torch.arange(mask.numel()) < length):
        raise ValueError(f"empty content or invalid right padding at {path}")
    return sample


def student_path(name):
    if name in ("pruned", "full"):
        return ROOT / CHECKPOINTS[name]
    if not re.fullmatch(r"[a-z0-9_]+_s\d+_\d+", name):
        raise ValueError(f"invalid stage 7 student name {name!r}")
    path = OUT / "train" / name
    if not (path / "complete.json").is_file():
        raise ValueError(f"incomplete training run {name}")
    return path / "final"


def teacher_info(teacher):
    path = ROOT / f"weights/FLUX.2-klein-base-{teacher}B"
    folder = path / "transformer"
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"missing teacher weights under {folder}")
    files.extend(sorted(folder.glob("*.json")))
    hashes = {f.name: digest(f) for f in files}
    sha = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return path, sha, model_depth(json.loads((folder / "config.json").read_text()))


def student_info(name, path, teacher_depth):
    weights_sha = digest(path / "model.safetensors")
    if name not in ("pruned", "full"):
        receipt = json.loads((path.parent / "complete.json").read_text())
        if receipt["sha256"] != weights_sha:
            raise ValueError(f"checkpoint hash mismatch for {name}")
    spec = path / "prune_spec.json"
    depth = model_depth(json.loads(spec.read_text())["base_config"])
    layers = auto_teacher_layers(list(HIDDEN), depth, teacher_depth)
    return dict(model=name, model_sha256=weights_sha, spec_sha256=digest(spec),
                teacher_hidden=dict(zip(HIDDEN, layers, strict=True)))


def load_model(path, device, layers):
    check_time()
    model = load_transformer(str(path), dtype=DTYPE).eval().requires_grad_(False)
    blocks = block_map(model)
    for layer in [*layers, *(f"double:{i}" for i in ATTN)]:
        kind, index = layer.split(":")
        if int(index) not in blocks[kind]:
            raise ValueError(f"missing layer {layer} in {path}")
    check_time()
    return model.to(device)


def inputs(samples, teacher, device):
    """Use the same packed FP32 CPU draw for all three times, regardless of batch boundaries."""
    batch = {k: torch.stack([s[k] for s in samples]) for k in ("latents", "prompt_embeds", "txt_mask")}
    shape = pack_latents(batch["latents"]).shape[1:]
    batch["noise"] = torch.stack([
        torch.randn(shape, device="cpu", dtype=torch.float32,
                    generator=torch.Generator(device="cpu").manual_seed(SEED + s["sample_index"]))
        for s in samples
    ])
    teacher_args = {}
    if teacher == 9:
        emb = torch.stack([s["teacher_prompt_embeds"] for s in samples]).to(device, DTYPE)
        teacher_args = dict(prompt_embeds=emb, txt_ids=prepare_text_ids(emb).to(device))
    for t in TIMES:
        batch["t"] = torch.full((len(samples),), t, dtype=torch.float32)
        yield t, prepare_fm_batch(batch, device, DTYPE), teacher_args


def forward(model, fb, hidden, **kwargs):
    check_time()
    with FeatureRecorder(model, hidden, ATTN, query_stride=STRIDE, detach=True) as rec:
        velocity = fm_forward(model, fb, **kwargs)
    if (velocity.shape != fb["target"].shape or set(rec.hidden) != set(hidden)
            or set(rec.attn) != set(ATTN)):
        raise ValueError("missing features or incorrect velocity shape")
    return velocity, rec.hidden, rec.attn


def metrics(student, target, fb, mapping):
    v_t, h_t, a_t = target
    v_s, h_s, a_s = forward(student, fb, HIDDEN)
    # The original losses reduce the batch (spatial also pools valid tokens).
    # Keep the batch axis and evaluate each image separately.
    values = []
    for i in range(len(v_s)):
        j = slice(i, i + 1)
        values.append(torch.stack([
            velocity_loss(v_s[j], v_t[j]), velocity_loss(v_s[j], fb["target"][j]),
            *(hidden_relation_loss(h_s[k][j], h_t[mapping[k]][j]) for k in HIDDEN),
            *(spatial_attention_loss(a_s[k][j], a_t[k][j], fb["txt_mask"][j]) for k in ATTN),
        ]))
    results = []
    for vel, rf, *layers in torch.stack(values).tolist():
        hid = dict(zip(HIDDEN, layers[:len(HIDDEN)], strict=True))
        attn = dict(zip((f"double:{k}" for k in ATTN), layers[len(HIDDEN):], strict=True))
        results.append(dict(vel_mse=vel, rf_mse=rf, hid_sum=sum(hid.values()), hid_layers=hid,
                            attn_sum=sum(attn.values()), attn_layers=attn))
    return results


@torch.inference_mode()
def evaluate_batch(teacher, students, samples, teacher_size, device, mapping):
    results = {name: [] for name in students}
    for _, fb, teacher_args in inputs(samples, teacher_size, device):
        target = forward(teacher, fb, mapping.values(), **teacher_args)
        for name, student in students.items():
            # Only one student's maps are live alongside the shared teacher maps.
            results[name].append(metrics(student, target, fb, mapping))
        del target
    return {name: [item for image in zip(*times, strict=True) for item in image]
            for name, times in results.items()}


def validate_metrics(row):
    for key, layers in (("hid", HIDDEN), ("attn", [f"double:{i}" for i in ATTN])):
        parts = row[f"{key}_layers"]
        if set(parts) != set(layers) or row[f"{key}_sum"] != sum(parts[k] for k in layers):
            raise ValueError(f"inconsistent {key} layers or sum")
    values = [row["vel_mse"], row["rf_mse"], *row["hid_layers"].values(), *row["attn_layers"].values()]
    if not all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("invalid or nonfinite alignment metric")


class Result:
    """Atomically checkpoint a prefix of complete microbatches, ordered by (sample_index, t)."""

    def __init__(self, folder, meta, rows):
        self.path = folder / f"{meta['model']}.jsonl"
        self.partial = self.path.with_suffix(".partial")
        self.meta, self.rows = meta, rows
        self.lines = []
        if self.path.exists() and self.partial.exists():
            raise ValueError(f"conflicting results for {self.path}")
        source = self.path if self.path.exists() else self.partial
        if source.exists():
            self.lines = source.read_text().splitlines(keepends=True)
            size, total = len(self.lines), len(rows) * len(TIMES)
            block = meta["batch"] * len(TIMES)
            if size != total and not (source == self.partial and 0 < size < total and size % block == 0):
                raise ValueError(f"incomplete or extra records in {source}")
            for n, line in enumerate(self.lines):
                row = json.loads(line)
                if not line.endswith("\n") or any(row.get(k) != v for k, v in self.identity(n).items()):
                    raise ValueError(f"misaligned record or changed inputs at {source}:{n + 1}")
                validate_metrics(row)
            if self.done == len(rows) and source == self.partial:
                self.partial.replace(self.path)

    @property
    def done(self):
        return len(self.lines) // len(TIMES)

    def identity(self, n):
        i, time_index = divmod(n, len(TIMES))
        row = self.rows[i]
        return dict(self.meta, sample_index=i, prompt_id=f"holdout-{i:03}", image_sha256=row["image_sha256"],
                    cache_sha256=row["cache_sha256"], noise_seed=SEED + i, t=TIMES[time_index])

    def append(self, batch_metrics):
        expected = min(self.meta["batch"], len(self.rows) - self.done) * len(TIMES)
        if len(batch_metrics) != expected:
            raise ValueError(f"wrong number of metrics for {self.path}")
        for values in batch_metrics:
            validate_metrics(values)
            row = dict(self.identity(len(self.lines)), **values)
            self.lines.append(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(self.lines))
        check_time()
        tmp.replace(self.partial)
        if self.done == len(self.rows):
            self.partial.replace(self.path)


def run_group(teacher, names, paths, results, rows, args):
    mapping = results[names[0]].meta["teacher_hidden"]
    students = {name: load_model(paths[name], args.device, HIDDEN) for name in names}
    start = min(results[name].done for name in names)
    for i in range(start, len(rows), args.batch):
        check_time()
        active = {name: model for name, model in students.items() if results[name].done == i}
        samples = [read_sample(j, rows[j]) for j in range(i, min(i + args.batch, len(rows)))]
        outputs = evaluate_batch(teacher, active, samples, args.teacher, args.device, mapping)
        for name, values in outputs.items():
            results[name].append(values)
        if (i + len(samples)) % 20 == 0 or i + len(samples) == len(rows):
            print(f"{names}: {i + len(samples)}/{len(rows)}", flush=True)


def run(args):
    check_time()
    paths = {name: student_path(name) for name in args.models}
    source_sha, rows = holdout(args.limit)
    teacher_path, teacher_sha, depth = teacher_info(args.teacher)
    dest = OUT / "alignment" if args.limit is None else OUT / "alignment_smoke" / f"n{args.limit}"
    folder = dest / f"t{args.teacher}"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = hashlib.sha256("".join(row["cache_sha256"] for row in rows).encode()).hexdigest()
    meta = dict(teacher=args.teacher, teacher_sha256=teacher_sha, source_sha256=source_sha,
                cache_manifest_sha256=manifest, device=args.device, dtype="bf16",
                batch=args.batch, query_stride=STRIDE, n=len(rows))
    results, pending = {}, []
    with ExitStack() as stack:
        for name, path in paths.items():
            lock = stack.enter_context((folder / f".{name}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            info = student_info(name, path, depth)
            result = results[name] = Result(folder, {**meta, **info}, rows)
            print(f"{result.path}: verified {result.done}/{len(rows)}", flush=True)
            if result.done < len(rows):
                pending.append(name)
        if not pending:
            return
        mapping = results[pending[0]].meta["teacher_hidden"]
        if any(results[name].meta["teacher_hidden"] != mapping for name in pending):
            raise ValueError("incompatible teacher layer mappings")
        if args.device == "cuda":
            # Leave 2 GiB outside the caching allocator for the CUDA context and libraries.
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, 50 * 2**30 / total), 0)
            torch.cuda.reset_peak_memory_stats()
        teacher = load_model(teacher_path, args.device, mapping.values())
        for start in range(0, len(pending), args.group_size):
            names = pending[start:start + args.group_size]
            run_group(teacher, names, paths, results, rows, args)
            gc.collect()
            if args.device == "cuda":
                print(f"peak allocated={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
                      f"reserved={torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
                torch.cuda.empty_cache()
        for name in pending:
            if results[name].done != len(rows) or not results[name].path.is_file():
                raise ValueError(f"incomplete alignment for {name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=int, choices=(9, 4), required=True)
    parser.add_argument("--models", nargs="+", required=True, help="pruned, full, or completed stage 7 run names")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", "--micro", type=int, choices=(1, 4), default=4)
    parser.add_argument("--group-size", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--limit", type=int, help="smoke test the first N images under alignment_smoke/nN")
    args = parser.parse_args(argv)
    if len(set(args.models)) != len(args.models):
        parser.error("duplicate student names")
    if args.limit is not None and not 1 <= args.limit <= N:
        parser.error(f"--limit must be between 1 and {N}")
    run(args)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    # Also stop if a native load or forward is still in progress at the cutoff.
    check_time()
    signal.setitimer(signal.ITIMER_REAL, max(0.001, STOP - time.time()))
    main()

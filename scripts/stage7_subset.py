"""Stage 7 四类泛化复评，全部为事后探索。

    CUDA_VISIBLE_DEVICES='' .venv/bin/python -B scripts/stage7_subset.py check
    CUDA_VISIBLE_DEVICES='' .venv/bin/python -B scripts/stage7_subset.py summary

调用方持有单卡锁并设置 CUDA_VISIBLE_DEVICES 后，每个模型单独调用一次
    .venv/bin/python -B scripts/stage7_subset.py run rn4_mix_s683_2400

三个子命令均可加 --dry-run 在 CPU 上检查，跳过写入、出图和评分。
"""

import argparse
import json
import math
import os
import random
import re
import sys
from typing import NamedTuple

import numpy as np

if __package__:
    from . import stage7_hps as hps
else:
    import stage7_hps as hps

import stage7_train as train

if str(train.ROOT) not in sys.path:
    sys.path.insert(0, str(train.ROOT))


FOLDER = hps.OUT / "hpsv2_subset"
SOURCE_COUNT = 3185
SAMPLE_SEED = 20261230
PER_CATEGORY = 64
GROUPS = {
    "replication": dict(label="注意力复验", steps=800, seeds=(685, 686),
                        arms=("a4", "v4", "n4"), contrasts=("a4-v4", "n4-v4", "n4-a4", "a4-full", "n4-full")),
    "long": dict(label="长训", steps=2400, seeds=(683, 684),
                 arms=("rv4", "rn4", "v4", "n4", "rf", "capp", "capp31"),
                 contrasts=("rn4-rv4", "rv4-rf", "rn4-n4", "capp31-capp", "capp31-full", "capp-full", "rn4-full")),
    "short": dict(label="剪枝起点短训", steps=800, seeds=(681, 682),
                  arms=("capp", "capp31", "capd", "capf"),
                  contrasts=("capp31-capp", "capd-capp", "capf-capp", "capp31-full")),
}


def model_name(arm, seed, steps):
    return f"{arm}_mix_s{seed}_{steps}"


TRAINED = {
    model_name(arm, seed, group["steps"]): (arm, seed, group["steps"])
    for group in GROUPS.values() for arm in group["arms"] for seed in group["seeds"]
}
NEW = tuple(name for name in TRAINED if name not in hps.MODELS)
NOTES = (
    "全部为事后探索。提示词和候选曾用于开发或筛选，不能视为独立验证。仅在本次 1,024 行内比较，"
    "不得混用 3,185 行或原始全量成绩。",
    "原始筛后索引从 0 起。按类别顺序从起点为 4 的倍数、同类且完整的四行批次中各抽 64 批，"
    "恢复原顺序，保留重复文本。参照取原图对应行，生成种子 42 和批内位置保持一致。"
    "每题 1 张，512 px，20 步，CFG 4.0。",
    "四类等权，类内按提示词行有放回配对重抽。两个指标、所有权重共用索引。"
    "同组同训练种子内左减右，每次重抽都先对齐再平均，两个种子齐全才报均值。"
    "缺表示无完整回执或缺少配对，JSON 中相应估计为 null。",
    "FULL 为固定历史 20,000 步权重。与其比较时，两个训练种子共享同一组历史图像。"
    "该对比同时涉及训练数据、日程或起点变化，仅用于考察部署候选。",
    "95% 百分位区间仅反映固定权重和生成设置下的提示词抽样波动。重复文本可能相关，"
    "未校正多重比较，不推断训练或生成方差。剪枝恢复仅一个起点种子，P31 与 P 的容量不同。"
    "HPSv2.1 和 CLIP 是代理分数，不能替代人工偏好或组合正确率。",
)


class Selection(NamedTuple):
    source: list
    source_audit: dict
    rows: list
    audit: dict

    def reference_indices(self):
        """Tie each score to the exact original row and position in the RNG batch."""
        indices = self.audit["source_indices"]
        if (hps.fingerprint(self.source) != self.audit["source_prompts_sha256"]
                or hps.fingerprint(self.source_audit) != self.audit["source_audit_sha256"]
                or hps.fingerprint(self.rows) != self.audit["prompts_sha256"]
                or hps.fingerprint(indices) != self.audit["indices_sha256"]):
            raise ValueError("参照题目或索引摘要不符")
        for j, (i, row) in enumerate(zip(indices, self.rows, strict=True)):
            if (type(i) is not int or not 0 <= i < len(self.source)
                    or i % hps.BATCH != j % hps.BATCH or row["batch_index"] != j % hps.BATCH
                    or row != dict(self.source[i], source_index=i)):
                raise ValueError(f"子集第 {j} 行与参照索引或批内位置不符")
        return indices


def select(source, source_audit):
    """Sample global batch starts. A category boundary never resets the batch clock."""
    batch = hps.BATCH
    if (batch != 4 or len(source) != SOURCE_COUNT or source_audit["filtered"]["count"] != SOURCE_COUNT
            or source_audit["category_order"] != list(hps.CATEGORIES)
            or hps.fingerprint(source) != source_audit["prompts_sha256"]
            or len({r["prompt_id"] for r in source}) != SOURCE_COUNT):
        raise ValueError("筛后题数、类别顺序、题号或摘要不符")
    for i, row in enumerate(source):
        if (row["category"] not in hps.CATEGORIES or row["seed"] != 42
                or type(row["batch_index"]) is not int or row["batch_index"] != i % batch):
            raise ValueError(f"筛后第 {i} 行类别、生成种子或批内位置不符")

    rng = random.Random(SAMPLE_SEED)
    indices, eligible = [], {}
    for cat in hps.CATEGORIES:
        starts = [i for i in range(0, len(source) - batch + 1, batch)
                  if all(r["category"] == cat for r in source[i:i + batch])]
        eligible[cat] = len(starts)
        for start in sorted(rng.sample(starts, PER_CATEGORY)):
            indices.extend(range(start, start + batch))
    rows = [dict(source[i], source_index=i) for i in indices]
    stats = hps.text_stats(rows)
    if (stats["categories"] != dict.fromkeys(hps.CATEGORIES, 256)
            or any(r["batch_index"] != j % batch for j, r in enumerate(rows))):
        raise ValueError("子集题数或批内位置不符")
    audit = dict(**stats, source_count=len(source), source_prompts_sha256=source_audit["prompts_sha256"],
                 source_audit_sha256=hps.fingerprint(source_audit), category_order=list(hps.CATEGORIES),
                 sample_seed=SAMPLE_SEED, batch=batch, batches_per_category=PER_CATEGORY, eligible_batches=eligible,
                 source_indices=indices, indices_sha256=hps.fingerprint(indices), prompts_sha256=hps.fingerprint(rows))
    return Selection(source, source_audit, rows, audit)


def check_last_step(name, receipt, steps, distill):
    fields = dict(t.split("=", 1) for t in receipt["last_step"].split() if "=" in t)
    if (fields.get("step") != str(steps - 1) or not re.fullmatch("[0-9a-f]{64}", receipt["sha256"])
            or not all(math.isfinite(float(val)) for val in fields.values())):
        raise ValueError(f"{name} 训练完成回执无效")
    for term in ("vel", "hid", "attn", "gt"):
        weight = distill[f"lambda_{term}"] if distill.get(f"use_{term}", True) else 0
        if float(fields[f"w_{term}"]) != weight or (f"loss_{term}" in fields) != bool(weight):
            raise ValueError(f"{name} 最后一步的 {term} 目标或权重不符")


def training_receipt(name, *, verify):
    """Reconstruct exactly what scripts/distill.py recorded before training."""
    from ecflux.utils import load_config

    arm, seed, steps = TRAINED[name]
    folder = hps.OUT / "train" / name
    done = hps.load(folder / "complete.json")
    protocol = hps.load(folder / "protocol.json")
    recorded = hps.load(folder / "run_config.json")
    cmd = train.command(arm, seed, steps, True, folder)
    cfg = load_config(train.ROOT / cmd[cmd.index("--config") + 1], cmd[cmd.index("--set") + 1:])
    if (protocol["cmd"] != cmd or recorded["argv"] != cmd[2:]
            or hps.encode(recorded["config"]) != hps.encode(cfg)):
        raise ValueError(f"{name} 训练配方与 stage7_train 不符")
    for file in ("configs/stage7.yaml", "configs/distill.yaml", "configs/base.yaml"):
        if protocol["digests"][file] != hps.digest(train.ROOT / file):
            raise ValueError(f"{name} 配方摘要不符 {file}")
    check_last_step(name, done, steps, cfg["distill"])
    source = hps.ROOT / cfg["student"]
    if arm in train.PRUNED_STUDENTS:
        pruning = hps.load(source.parent / "complete.json")
        if (pruning["smoke"] is not False or pruning["arm"] != arm[3:].upper()
                or pruning["seed"] != 681 or pruning["attempted_steps"] != 12000
                or hps.digest(source / "prune_spec.json") != protocol["spec_sha256"]
                or not re.fullmatch("[0-9a-f]{64}", protocol["source_sha256"])
                or (verify and hps.digest(source / "model.safetensors") != protocol["source_sha256"])):
            raise ValueError(f"{name} 剪枝起点回执或 SHA256 不符")

    final = folder / "final"
    model = final / "model.safetensors"
    spec = final / "prune_spec.json"
    structure = hps.load(spec)
    original = hps.load(source / "prune_spec.json")
    original.pop("extra", None)
    # distill.py adds this path after saving run_config.json.
    cfg["distill"]["grad_diagnostics"]["path"] = str(folder / "grad_diagnostics.jsonl")
    if structure.pop("extra")["distill"] != cfg["distill"] or structure != original:
        raise ValueError(f"{name} 最终蒸馏目标或剪枝结构不符")
    if not model.is_file() or not model.stat().st_size or (verify and hps.digest(model) != done["sha256"]):
        raise ValueError(f"{name} 最终权重缺失或 SHA256 不符")
    return dict(arm=arm, seed=seed, steps=steps, protocol_sha256=hps.fingerprint(protocol),
                config_sha256=hps.fingerprint(recorded), complete_sha256=hps.fingerprint(done),
                weights={str(model.relative_to(hps.ROOT)): done["sha256"],
                         str(spec.relative_to(hps.ROOT)): hps.digest(spec)})


def settings(name, audit, *, verify):
    if name not in NEW:
        raise ValueError(f"仅允许复评新权重 {name}")
    receipt = training_receipt(name, verify=verify)
    # Share the 4B encoder, VAE, scorers and generation protocol. Replace both
    # stage 5 transformer files with the requested training directory's files.
    config = hps.settings("pruned", audit, verify=False)
    weights = config["weights"]
    for file in ("model.safetensors", "prune_spec.json"):
        del weights[f"{hps.CHECKPOINTS['pruned']}/{file}"]
    if verify:
        for key, sha in weights.items():
            if hps.digest(hps.ROOT / key) != sha:
                raise ValueError(f"权重 SHA256 不符 {key}")
    weights.update(receipt.pop("weights"))
    return dict(config, model=name, train_seed=receipt["seed"], training=receipt)


def evaluation(name, selection, *, run=False):
    """Only the new tree is writable. Commit each full batch before resuming."""
    config = settings(name, selection.audit, verify=run)
    folder = FOLDER / name
    lock, mark, aux = (folder / key for key in ("settings.json", "complete.json", "aux.jsonl"))
    if run:
        if FOLDER.is_symlink() or folder.is_symlink() or any(p.is_symlink() for p in folder.rglob("*")):
            raise ValueError(f"复评目录含符号链接 {folder}")
        if not lock.exists():
            folder.mkdir(parents=True, exist_ok=True)
            if any(folder.iterdir()):
                raise ValueError(f"非空目录缺少设置 {folder}")
            hps.write(lock, hps.encode(config))
    if hps.encode(hps.load(lock)) != hps.encode(config):
        raise ValueError(f"复评设置发生变化 {folder}")
    grid = hps.GenerationGrid(folder, selection.rows, config)
    resume = run and not mark.exists()
    grid.scan(resume=resume and not aux.exists())
    if resume and not aux.exists():
        import stage7_eval

        if len(grid.hashes) != len(grid):
            (folder / "batches").mkdir(exist_ok=True)
            stage7_eval.generate(name, folder, grid, 1)
            grid.finish_batch()
        stage7_eval.image_scores(grid.records(), aux)
    values = hps.scores(aux, grid.records())
    done = dict(model=name, count=len(grid), settings_sha256=grid.config_sha, aux_sha256=hps.digest(aux))
    if resume:
        hps.write(mark, hps.encode(done))
    elif hps.load(mark) != done:
        raise ValueError(f"复评完成回执不符 {mark}")
    return values


def reference(name, selection):
    """Validate and align all 3,185 rows by ID and image path before indexing."""
    if name not in hps.MODELS:
        raise ValueError(f"未知参照 {name}")
    indices = selection.reference_indices()
    if name in TRAINED:
        training_receipt(name, verify=False)
    values = hps.evaluation(name, selection.source, selection.source_audit, run=False)
    return values[indices]


def summarize(vectors):
    """Each vector includes the observed row followed by the same stratified draws."""
    results = {}
    for key, group in GROUPS.items():
        def paired(left, right=None):
            pairs = {}
            for seed in group["seeds"]:
                value = vectors.get(model_name(left, seed, group["steps"]))
                if right:
                    baseline = vectors.get(right if right in hps.HISTORY else model_name(right, seed, group["steps"]))
                    value = value - baseline if value is not None and baseline is not None else None
                pairs[str(seed)] = value
            avg = np.mean(list(pairs.values()), axis=0) if all(v is not None for v in pairs.values()) else None
            return dict(by_seed={s: hps.estimate(v) for s, v in pairs.items()}, mean=hps.estimate(avg))

        results[key] = dict(models={arm: paired(arm) for arm in group["arms"]},
                            contrasts={pair: paired(*pair.split("-")) for pair in group["contrasts"]})
    return dict(groups=results, historical={name: hps.estimate(vectors.get(name)) for name in hps.HISTORY})


def build_report(selection):
    inputs, runs = {}, {}
    for name in (*hps.MODELS, *NEW):
        old = name in hps.MODELS
        folder = (hps.FOLDER if old else FOLDER) / name
        _, seed, steps = TRAINED.get(name, (None, None, None))
        mark = folder / "complete.json"
        status = dict(train_seed=seed, steps=steps, source=folder.parent.name, complete=mark.is_file(),
                      batches=len(list((folder / "batches").glob("*.json"))),
                      expected_batches=math.ceil(len(selection.source if old else selection.rows) / hps.BATCH))
        if status["complete"]:
            inputs[name] = reference(name, selection) if old else evaluation(name, selection)
            status["receipt"] = hps.load(mark)
        runs[name] = status
    samples = hps.bootstrap(selection.rows, inputs, draws=hps.DRAWS)
    metrics = {key: summarize({name: data[:, :, j] for name, data in samples.items()})
               for j, key in enumerate(hps.METRICS)}
    return dict(dataset=selection.audit, exploratory=True, notes=NOTES, generation_seed=42,
                groups=GROUPS, runs=runs, missing=[n for n in runs if n not in inputs],
                draws=hps.DRAWS, bootstrap_seed=hps.BOOTSTRAP_SEED, metrics=metrics)


def markdown(report):
    audit = report["dataset"]
    lines = ["# Stage 7 四类泛化复评 · 事后探索", "",
             f"已完成 {len(report['runs']) - len(report['missing'])} / {len(report['runs'])} 个权重。"
             f"每类 256 行，抽题种子 {audit['sample_seed']}。"
             f"配对重抽 {report['draws']:,} 次，重抽种子 {report['bootstrap_seed']}。", "",
             *[f"- {note}" for note in report["notes"]],
             f"- 题目 SHA256 `{audit['prompts_sha256']}`",
             f"- 原索引 SHA256 `{audit['indices_sha256']}`"]
    if report["missing"]:
        lines.extend(["", "## 缺少完整结果的权重", ""])
        for name in report["missing"]:
            run = report["runs"][name]
            lines.append(f"- `{name}` 已记录 {run['batches']} / {run['expected_batches']} 批")

    header = ["", "| 模型或对照 | 训练种子 | 四类等权 [95% 区间] | " + " | ".join(hps.CATEGORIES) + " |",
              "|---|---:|---:|---:|---:|---:|---:|"]

    def row(label, seed, result):
        cells = ["缺"] * 5
        if result is not None:
            lo, hi = result["ci95"]
            cells = [f"{result['macro']:.5f} [{lo:.5f}, {hi:.5f}]"]
            cells.extend(f"{result['categories'][cat]:.5f}" for cat in hps.CATEGORIES)
        lines.append(f"| {label} | {seed} | " + " | ".join(cells) + " |")

    for key, metric in hps.METRICS.items():
        table = report["metrics"][key]
        lines.extend(["", f"## {metric}", "", "### 历史权重", *header])
        for name, result in table["historical"].items():
            row(name, "固定", result)
        for group, spec in report["groups"].items():
            lines.extend(["", f"### {spec['label']} · {spec['steps']} 步", *header])
            section = table["groups"][group]
            for name, estimates in {**section["contrasts"], **section["models"]}.items():
                label = "−".join(arm.removeprefix("cap").upper() for arm in name.split("-"))
                for seed, result in estimates["by_seed"].items():
                    model = model_name(name, seed, spec["steps"]) if name in section["models"] else None
                    row(f"{label} `{model}`" if model else label, seed, result)
                row(label, "双种子均值", estimates["mean"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="校验筛后原题并写入 prompts.json")
    run = commands.add_parser("run", help="由调用方持有外部单卡锁，续跑一个新权重")
    run.add_argument("model", choices=NEW)
    summary = commands.add_parser("summary", help="只用 CPU 核验并汇总已有结果")
    for command in (check, run, summary):
        command.add_argument("--dry-run", action="store_true", help="仅用 CPU，不写入文件")
    args = parser.parse_args(argv)
    if (args.command == "run" and not args.dry_run
            and not re.fullmatch("[0-9]+", os.environ.get("CUDA_VISIBLE_DEVICES", ""))):
        parser.error("run 要求外部锁定单卡并设置 CUDA_VISIBLE_DEVICES 为单个卡号")
    try:
        selection = select(*hps.prompts())
        manifest = FOLDER / "prompts.json"
        if FOLDER.is_symlink():
            raise ValueError(f"复评目录不能是符号链接 {FOLDER}")
        if manifest.exists() and hps.encode(hps.load(manifest)) != hps.encode(selection.audit):
            raise ValueError(f"已有题目摘要或索引不符 {manifest}")
        if args.command == "check":
            if not args.dry_run and not manifest.exists():
                FOLDER.mkdir(parents=True, exist_ok=True)
                hps.write(manifest, hps.encode(selection.audit) + "\n")
            print(hps.encode({k: v for k, v in selection.audit.items() if k != "source_indices"}))
        elif args.command == "run":
            if args.dry_run:
                config = settings(args.model, selection.audit, verify=True)
                print(args.model, "已核验配方及权重", hps.fingerprint(config))
                return
            os.chdir(hps.ROOT)
            os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                              HF_HOME=str(hps.ROOT / "weights/hf_home"), TORCH_HOME=str(hps.ROOT / "weights/torch_home"),
                              HPSV2_CHECKPOINT=str(hps.ROOT / "weights" / hps.HPS_WEIGHT))
            evaluation(args.model, selection, run=True)
            print(args.model, "已核验", len(selection.rows), "行")
        else:
            report = build_report(selection)
            text = markdown(report)
            data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
            if args.dry_run:
                print(text, end="")
            else:
                FOLDER.mkdir(parents=True, exist_ok=True)
                hps.write(FOLDER / "summary.json", data)
                hps.write(FOLDER / "summary.md", text)
                print(f"{FOLDER}/summary.{{json,md}}，缺 {len(report['missing'])} 个权重")
    except (ValueError, KeyError, OSError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

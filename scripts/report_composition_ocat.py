"""Audit saved round-2 RF/OCAT artifacts and write a Chinese report on CPU."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import fmean

from summarize_composition_pilot import (
    CATEGORIES, FILES, coverage_difference, delta_scores, mean_scores, paired_bootstrap,
    percentile, read_evaluation, read_object, read_prompt_manifest, write_report,
)
from task1_composition import sha as hash_file


EXPERIMENT = "composition_ocat_round2"
ARMS = ("RF", "OCAT")
TRAIN_SEEDS = (561, 562)
GEN_SEEDS = (29101, 29102)
STEPS, GLOBAL_BATCH, MICRO_BATCH, WORLD_SIZE = 800, 64, 4, 2
IMAGES, PAIRS = STEPS * GLOBAL_BATCH, STEPS * GLOBAL_BATCH // 10
OPTIMIZER = "AdamW8bit"
TARGET = ("position", "attribute_binding")
LABELS = {"counting": "计数", "position": "位置", "attribute_binding": "属性绑定", "multi_object": "多物体"}
PROMPT_FILES = {"composition": Path("prompts/eval_256.jsonl"), "pexels": Path("data/hps_holdout.jsonl")}
EVAL_FILES = (*FILES, "quality_manifest.json")
CHECKPOINT = Path("training/final/model.safetensors")
TRAIN_DATA = Path("data/train.jsonl")
TRAIN_METRICS = Path("training/train_metrics.jsonl")
PREPARED = Path("prompts/manifest.json")
PAIR_COVERAGE = Path("data/pair_coverage.json")
PAIR_SELECTIONS = Path("data/pair_selections.jsonl")
MIX = Path("data/training_mix.json")
QUALITY_HASHES = (
    "hps_sha256", "detector_sha256", "blip_sha256", "quality_code_sha256",
    "composition_code_sha256", "generate_code_sha256", "generation_code_sha256",
    "flux_code_sha256", "scoring_code_sha256",
)
SAMPLING = {"height": 512, "width": 512, "steps": 20, "CFG": 4.0}
COMPOSITION_RULES = {"detector_threshold": .5, "nms_iou": .5, "vqa_yes_threshold": .5,
                     "geometric_rule": "strict box-center ordering"}
STATES = {"waiting": "等待第一轮", "preparing": "准备数据", "running": "训练或评测进行中",
          "blocked": "受阻", "skipped": "已跳过", "incomplete": "尚未完成", "invalid": "校验未通过"}
CONDITIONAL_METHOD = (
    "每个训练种子内，先对同一提示词、同一生成种子的 OCAT−RF 差值在两个生成种子上取平均，"
    "再在各类别与 Pexels 层内按提示词有放回抽样。主终点在每次重采样中取位置与属性绑定两个分项的等权平均。"
    "区间为给定检查点与生成种子的提示词百分位区间。两训练种子的均值为描述量。"
)


def require(condition, path, message):
    if not condition:
        raise ValueError(f"{path}：{message}")


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def match_fields(record, expected, path):
    require(isinstance(record, dict), path, "应为 JSON 对象")
    for key, value in expected.items():
        actual = record.get(key)
        require(actual == value and type(actual) is type(value), path, f"{key} 应为 {value}")


def eval_dir(run, gen):
    return run / "evaluation" / f"seed_{gen}"


def paired_target_bootstrap(pairs, reps, rng_seed):
    strata = {category: [] for category in TARGET}
    for identity, (category, _) in sorted(pairs[0][0].prompts.items()):
        if category in strata:
            strata[category].append(fmean(left.correct[identity] - right.correct[identity]
                                          for left, right in pairs))
    rng = random.Random(rng_seed)
    draws = sorted(fmean(fmean(rng.choices(values, k=len(values))) for values in strata.values())
                   for _ in range(reps))
    return {"delta": fmean(fmean(values) for values in strata.values()),
            "ci95": [percentile(draws, p) for p in (.025, .975)],
            "n_prompts": sum(map(len, strata.values()))}


def add_target(scores):
    return {**scores, "target": fmean(scores["categories"][category] for category in TARGET)}


def read_inventory(root):
    composition, pexels = (root / PROMPT_FILES[name] for name in ("composition", "pexels"))
    comp_rows = read_prompt_manifest(composition, CATEGORIES)
    pexels_rows = read_prompt_manifest(pexels, ("pexels",))
    require(Counter(category for category, _ in comp_rows.values()) == dict.fromkeys(CATEGORIES, 64),
            composition, "四类各应有 64 条冻结提示词")
    require(len(pexels_rows) == 200 and all(is_sha256(i.removeprefix("pexels-")) for i in pexels_rows),
            pexels, "应有 200 个不同的 Pexels 图像 SHA-256")
    require(comp_rows.keys().isdisjoint(pexels_rows), composition, "组合与 Pexels 提示词 ID 重合")
    return comp_rows | pexels_rows, {
        "composition_sha256": hash_file(composition), "pexels_sha256": hash_file(pexels),
    }


def json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def audit_training_data(root, prompts):
    raw = (root / TRAIN_DATA).read_bytes()
    lines = raw.splitlines()
    require(len(lines) == IMAGES, TRAIN_DATA, f"应有 {IMAGES} 个训练槽位")
    pair_ids = []
    for line in lines:
        row = json.loads(line)
        require(isinstance(row, dict), TRAIN_DATA, "训练槽位应为 JSON 对象")
        pair_id = row.get("pair_id")
        require(pair_id is None or type(pair_id) is int or isinstance(pair_id, str) and pair_id.strip(),
                TRAIN_DATA, "pair_id 无效")
        pair_ids.append(pair_id)
        if pair_id is None and is_sha256(image_hash := row.get("image_sha256")):
            require(f"pexels-{image_hash}" not in prompts, TRAIN_DATA, "训练图像与 Pexels 留出集重合")
    counts = Counter(pair_id for pair_id in pair_ids if pair_id is not None)
    require(len(counts) == PAIRS and all(count == 2 for count in counts.values()),
            TRAIN_DATA, "应有 5120 个配对槽位 ID，每个 ID 对应两张图")
    return hashlib.sha256(raw).hexdigest(), json_sha256(pair_ids)


def read_pair_coverage(root):
    coverage = read_object(root / PAIR_COVERAGE)
    match_fields(coverage, {"phase": "assemble", "schema_version": 1}, PAIR_COVERAGE)
    teacher = coverage.get("teacher")
    require(teacher in ("4B", "9B", "Imago-4B") and is_sha256(coverage.get("teacher_selection_sha256")),
            PAIR_COVERAGE, "教师或试选指纹无效")
    stats = coverage.get("pair_coverage")
    require(isinstance(stats, dict) and stats.keys() == set(TARGET), PAIR_COVERAGE, "成对类别不符")
    for category, row in stats.items():
        keys = ("total_pairs", "both_accepted", "same_draw", "different_draw", "neither_accepted", "one_side_accepted")
        require(isinstance(row, dict) and all(type(row.get(k)) is int and row[k] >= 0 for k in keys),
                PAIR_COVERAGE, f"{category} 覆盖数无效")
        match_fields(row, {"total_pairs": row["both_accepted"] + row["one_side_accepted"] + row["neither_accepted"],
                           "both_accepted": row["same_draw"] + row["different_draw"]}, PAIR_COVERAGE / category)
    minimum = {"position": 24, "attribute_binding": 16}
    match_fields(coverage.get("minimum_verified_pairs"), minimum, PAIR_COVERAGE / "minimum_verified_pairs")
    minimums_met = all(stats[category]["both_accepted"] >= limit for category, limit in minimum.items())
    match_fields(coverage, {"minimums_met": minimums_met}, PAIR_COVERAGE)
    pools = coverage.get("candidate_pools")
    require(isinstance(pools, dict) and pools.keys() == {"round1", "reversal"}, PAIR_COVERAGE, "候选缓存清单不符")
    references = {}
    for key, path in (("round1", f"teachers/full/{teacher}"), ("reversal", "teachers/reversals")):
        pool = pools[key]
        label = PAIR_COVERAGE / key
        require(isinstance(pool, dict), label, "候选缓存无效")
        match_fields(pool.get("protocol"), {"model": teacher, "draw_seeds": [61911, 61912, 61913, 61914],
                                            "resolution": 512, "steps": 20, "cfg": 4.0}, label)
        hashes = {name: pool.get(name) for name in ("index_sha256", "scores_sha256")}
        require(all(map(is_sha256, hashes.values())), label, "缓存指纹无效")
        references[key] = {"root": key if key == "round1" else "round2", "directory": path, **hashes}
    return coverage, {"teacher": teacher, "teacher_selection_sha256": coverage["teacher_selection_sha256"],
                      "categories": stats, "candidate_caches": references,
                      "minimum_verified_pairs": minimum, "minimums_met": minimums_met}


def audit_assembly(root, coverage, data_sha, prompt_hashes, gate):
    match_fields(coverage, {"minimums_met": True, "prepared_manifest_sha256": hash_file(root / PREPARED)}, PAIR_COVERAGE)
    source_gate = coverage.get("round1_gate")
    match_fields(source_gate, {"passed": True}, PAIR_COVERAGE / "round1_gate")
    if gate is not None:
        require(source_gate == gate, PAIR_COVERAGE, "成对数据与状态文件登记的第一轮门控不符")
    match_fields(coverage.get("files"), {str(PAIR_SELECTIONS): hash_file(root / PAIR_SELECTIONS)}, PAIR_COVERAGE / "files")
    prepared = read_object(root / PREPARED)
    match_fields(prepared.get("files"), {str(path): prompt_hashes[f"{name}_sha256"] for name, path in PROMPT_FILES.items()},
                 PREPARED / "files")
    mix = read_object(root / MIX)
    match_fields(mix, {"pair_coverage_sha256": hash_file(root / PAIR_COVERAGE)}, MIX)
    for key in ("teacher", "pair_coverage", "candidate_pools", "minimum_verified_pairs", "round1_gate"):
        require(mix.get(key) == coverage.get(key), MIX, f"{key} 与成对覆盖回执不符")
    match_fields(mix.get("files"), {str(TRAIN_DATA): data_sha}, MIX / "files")
    schedule = mix.get("schedule")
    match_fields(schedule, {"rows": IMAGES, "synthetic_rows": 2 * PAIRS, "pair_occurrences": PAIRS,
                            "synthetic_micros": 2 * PAIRS // MICRO_BATCH,
                            "steps": STEPS, "global_batch_size": GLOBAL_BATCH, "micro_batch_size": MICRO_BATCH},
                 MIX / "schedule")
    match_fields(schedule.get("synthetic_rows_by_category"), dict.fromkeys(TARGET, PAIRS), MIX / "schedule")
    exposure = schedule.get("pair_occurrences_by_draw_match")
    require(isinstance(exposure, dict) and exposure.keys() <= {"same_draw", "different_draw"}
            and all(type(n) is int and n >= 0 for n in exposure.values()) and sum(exposure.values()) == PAIRS,
            MIX, "按候选种子归类的配对曝光应合计 5120")
    return schedule


def audit_metrics(root, run, arm, receipt):
    path = run / TRAIN_METRICS
    raw = (root / path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == receipt.get("metrics_sha256"), path, "SHA-256 与回执不符")
    lines = raw.splitlines()
    require(len(lines) == STEPS and raw.endswith(b"\n"), path, "应有 800 条完整的训练指标记录")
    samples, gpu_samples, synthetic_by_step = [], [], []
    for step, line in enumerate(lines):
        row = json.loads(line)
        label = f"{path} 更新 {step}"
        match_fields(row, {"step": step, "optimizer": OPTIMIZER}, label)
        images = row.get("synthetic_images")
        require(type(images) is int and 0 <= images <= GLOBAL_BATCH and images % MICRO_BATCH == 0,
                label, "成对合成图数应为完整微批次")
        match_fields(row, {"swapped_pairs": images // 2 if arm == "OCAT" else 0}, label)
        synthetic_by_step.append(images)
        if positive_number(seconds := row.get("step_seconds")):
            samples.append(seconds)
        if positive_number(seconds := row.get("gpu_seconds")):
            gpu_samples.append(seconds)
    require(sum(synthetic_by_step) == 2 * PAIRS, path, "应累计记录 10240 张成对合成图和 5120 对曝光")
    if len(gpu_samples) == STEPS:
        seconds = receipt.get("committed_update_gpu_seconds")
        require(positive_number(seconds) and math.isclose(seconds, math.fsum(gpu_samples), rel_tol=1e-12),
                path, "已提交更新的 GPU 秒数与回执不符")
    timing = {"mean_step_seconds": fmean(samples), "logged_steps": len(samples), "step_source": str(path)} if samples else {}
    return synthetic_by_step, timing


def audit_training(root, run, arm, seed, data_sha, pair_ids_sha):
    receipt_path, inputs_path = run / "completed.json", run / "training_inputs.json"
    receipt, inputs = read_object(root / receipt_path), read_object(root / inputs_path)
    match_fields(receipt, {"steps": STEPS, "arm": arm, "seed": seed, "optimizer": OPTIMIZER}, receipt_path)
    expected_hashes = {"input_sha256": inputs_path, "sha256": run / CHECKPOINT,
                       "spec_sha256": (run / CHECKPOINT).with_name("prune_spec.json")}
    if "attempts_sha256" in receipt:
        expected_hashes["attempts_sha256"] = run / TRAIN_METRICS.with_name("update_attempts.jsonl")
    for key, path in expected_hashes.items():
        require(is_sha256(receipt.get(key)) and hash_file(root / path) == receipt[key], path, "SHA-256 与回执不符")
    match_fields(inputs, {"data_sha256": data_sha, "images": IMAGES, "synthetic_pairs": PAIRS}, inputs_path)
    config = inputs.get("config")
    match_fields(config, {"seed": seed, "arm": arm}, inputs_path / "config")
    match_fields(config.get("objective"), {"shared_pair_noise_and_t": True, "swap_text": arm == "OCAT",
                                          "synthetic_fraction": .2, "lambda": 1.0, "tau": .01},
                 inputs_path / "config/objective")
    match_fields(config.get("train"), {"max_steps": STEPS, "global_batch_size": GLOBAL_BATCH,
                                      "micro_batch_size": MICRO_BATCH, "world_size": WORLD_SIZE,
                                      "optimizer": OPTIMIZER}, inputs_path / "config/train")
    hashes = ("student_sha256", "spec_sha256", "image_inventory_sha256")
    for key in hashes:
        require(is_sha256(inputs.get(key)), inputs_path, f"{key} 应为 SHA-256")
    encoders = inputs.get("encoder_sha256")
    require(isinstance(encoders, dict) and encoders and all(map(is_sha256, encoders.values())),
            inputs_path, "编码器指纹无效")
    plan = inputs.get("stochastic_plan")
    match_fields(plan, {"seed": seed, "length": IMAGES, "global_batch": GLOBAL_BATCH,
                        "micro_batch": MICRO_BATCH, "world_size": WORLD_SIZE, "layout": "paired_microbatches_v1",
                        "pair_ids_sha256": pair_ids_sha},
                 inputs_path / "stochastic_plan")
    fingerprint = json_sha256({key: value for key, value in plan.items() if key != "fingerprint"})
    require(plan.get("fingerprint") == fingerprint, inputs_path, "随机训练计划指纹无效")
    synthetic_by_step, timing = audit_metrics(root, run, arm, receipt)
    return {
        "steps": STEPS, "sha256": receipt["sha256"], "final_spec_sha256": receipt["spec_sha256"],
        "input_sha256": receipt["input_sha256"], "metrics_sha256": receipt["metrics_sha256"],
        "data_sha256": data_sha, "data_file_verified": str(TRAIN_DATA),
        "stochastic_plan_sha256": fingerprint, "pair_ids_sha256": plan["pair_ids_sha256"],
        "synthetic_images": 2 * PAIRS, "synthetic_pairs": PAIRS, "swapped_pairs": PAIRS if arm == "OCAT" else 0,
        "optimizer": OPTIMIZER, "encoder_sha256": encoders, **{key: inputs[key] for key in hashes},
    }, synthetic_by_step, training_time(receipt, timing, run)


def audit_evaluation(root, run, gen, checkpoint_hash, prompts, prompt_hashes):
    directory = root / eval_dir(run, gen)
    manifest = read_object(directory / "quality_manifest.json")
    expected = {**prompt_hashes, "checkpoint_sha256": checkpoint_hash, "seed": gen, **SAMPLING}
    for key, value in expected.items():
        actual = manifest.get(key)
        require(actual == value and (key == "CFG" or type(actual) is type(value)), directory,
                f"quality_manifest.json 的 {key} 与冻结输入不符")
    for key in QUALITY_HASHES:
        require(is_sha256(manifest.get(key)), directory, f"quality_manifest.json 缺少有效的 {key}")
    require(manifest.get("counting_policy") == "target_only_v2", directory, "应使用 target_only_v2 计数政策")
    quality = read_object(directory / "quality.json")
    protocol_hash = json_sha256(manifest)
    require(quality.get("protocol_sha256") == protocol_hash and "student" in quality, directory,
            "quality.json 的协议指纹或学生检查点标识无效")
    try:
        evaluation = read_evaluation(directory, gen, root / run / CHECKPOINT, run)
    except ValueError as exc:
        raise ValueError(f"{directory}：{exc}") from exc
    difference = coverage_difference(prompts, evaluation.prompts)
    require(not difference, directory, f"评测与冻结提示词不符（{difference}）")
    expected_composition = {**COMPOSITION_RULES, "prompt_sha256": manifest["composition_sha256"],
                            "code_sha256": manifest["composition_code_sha256"],
                            **{key: manifest[key] for key in ("detector_sha256", "blip_sha256", "counting_policy")}}
    for key, value in expected_composition.items():
        require(evaluation.protocol.get(key) == value, directory, f"composition.json 的 {key} 与评测协议不符")
    common = {key: value for key, value in manifest.items() if key not in ("checkpoint_sha256", "seed")}
    return evaluation, common, protocol_hash


def positive_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def training_time(receipt, timing, run):
    result = {**timing}
    for key in ("committed_update_gpu_seconds", "update_gpu_seconds"):
        if positive_number(receipt.get(key)):
            result[key.replace("seconds", "hours")] = receipt[key] / 3600
    if type(executed := receipt.get("executed_updates")) is int and executed >= STEPS:
        result["executed_updates"] = executed
    wall = receipt.get("wall_seconds")
    if positive_number(wall):
        result["wall_seconds"] = wall
    gpu_seconds = receipt.get("gpu_seconds")
    if positive_number(gpu_seconds):
        result.update(gpu_hours=gpu_seconds / 3600, gpu_source=str(run / "completed.json"),
                      gpu_basis="logged_sessions" if positive_number(wall) else "update_attempts")
        if "attempts_sha256" in receipt:
            result["attempts_sha256"] = receipt["attempts_sha256"]
    return result


def required_paths(runs):
    yield from PROMPT_FILES.values()
    yield from (TRAIN_DATA, PREPARED, PAIR_COVERAGE, PAIR_SELECTIONS, MIX)
    for run in runs.values():
        for name in ("completed.json", "training_inputs.json", CHECKPOINT, CHECKPOINT.with_name("prune_spec.json"), TRAIN_METRICS):
            yield run / name
        for gen in GEN_SEEDS:
            for name in EVAL_FILES:
                yield eval_dir(run, gen) / name


def summarize(root, runs, reps, rng_seed, state, gate, coverage, assembly):
    prompts, prompt_hashes = read_inventory(root)
    data_sha, pair_ids_sha = audit_training_data(root, prompts)
    assembly_schedule = audit_assembly(root, coverage, data_sha, prompt_hashes, gate)
    evaluations, training_reference, plans, schedules = {}, {}, {}, {}
    results = {arm: {} for arm in ARMS}
    quality_protocol = None
    for (arm, seed), run in runs.items():
        training, synthetic_by_step, timing = audit_training(root, run, arm, seed, data_sha, pair_ids_sha)
        for key in ("student_sha256", "spec_sha256", "image_inventory_sha256", "encoder_sha256"):
            require(training[key] == training_reference.setdefault(key, training[key]), run / "training_inputs.json",
                    f"{key} 与其他训练回执不符")
        fingerprint = training["stochastic_plan_sha256"]
        require(fingerprint == plans.setdefault(seed, fingerprint), run / "training_inputs.json",
                "随机训练计划指纹与同训练种子对照组不符")
        require(synthetic_by_step == schedules.setdefault(seed, synthetic_by_step), run / TRAIN_METRICS,
                "合成图步序与同训练种子对照组不符")
        cells = {}
        for gen in GEN_SEEDS:
            evaluation, common, protocol_hash = audit_evaluation(root, run, gen, training["sha256"], prompts, prompt_hashes)
            if quality_protocol is None:
                quality_protocol = common
            different = sorted(k for k in common.keys() | quality_protocol.keys()
                               if k not in common or k not in quality_protocol or common[k] != quality_protocol[k])
            require(not different, eval_dir(run, gen), f"跨组评测协议不一致（{', '.join(different)}）")
            evaluations[arm, seed, gen] = evaluation
            cells[str(gen)] = {"scores": add_target(evaluation.scores), "protocol_sha256": protocol_hash}
        results[arm][str(seed)] = {
            "checkpoint": str(run / CHECKPOINT), "training_audit": training,
            "evaluations": cells, "time": timing,
            "mean_across_generation_seeds": add_target(mean_scores([cell["scores"] for cell in cells.values()])),
        }

    per_seed = {}
    for seed in TRAIN_SEEDS:
        pairs = [(evaluations["OCAT", seed, gen], evaluations["RF", seed, gen]) for gen in GEN_SEEDS]
        per_seed[str(seed)] = {"target": paired_target_bootstrap(pairs, reps, rng_seed),
                               **paired_bootstrap(pairs, reps, rng_seed)}
    return {
        "experiment": EXPERIMENT, "status": "complete", "run_state": state, "round1_gate": gate,
        "training_seeds": TRAIN_SEEDS, "generation_seeds": GEN_SEEDS,
        "budget": {"steps": STEPS, "global_batch_size": GLOBAL_BATCH, "micro_batch_size": MICRO_BATCH,
                   "initial_model": "PruneOnly", "student_update": "full_model", "positive_images": IMAGES,
                   "synthetic_pair_exposures": PAIRS, "ocat_extra_microbatches_per_run": 2 * PAIRS // MICRO_BATCH},
        "primary_endpoint": {"key": "target", "categories": TARGET, "aggregation": "equal_weight_mean"},
        "bootstrap": {"replicates": reps, "seed": rng_seed, "method": CONDITIONAL_METHOD},
        "coverage": {"prompt_manifests": {name: str(path) for name, path in PROMPT_FILES.items()},
                     "prompt_counts": dict(Counter(category for category, _ in prompts.values())),
                     "quality_protocol": quality_protocol},
        "assembly": {**assembly, "pair_occurrences_by_draw_match": assembly_schedule["pair_occurrences_by_draw_match"],
                     "synthetic_rows_by_category": assembly_schedule["synthetic_rows_by_category"]},
        "data_sha256": data_sha, "runs": results,
        "means_across_training_seeds": {arm: add_target(mean_scores(
            [row["mean_across_generation_seeds"] for row in results[arm].values()])) for arm in ARMS},
        "contrasts": {"OCAT-RF": {"per_training_seed": per_seed,
                                  "pooled_descriptive": add_target(mean_scores([delta_scores(row)
                                                                               for row in per_seed.values()]))}},
    }


def state_lines(state, gate):
    lines = []
    if reason := state.get("reason"):
        lines += [f"运行原因：{reason}", ""]
    if updated := state.get("updated_utc"):
        lines += [f"状态更新时间（UTC）：{updated}", ""]
    if isinstance(gate, dict):
        lines += ["## 第一轮 C−B 门控记录", ""]
        passed = gate.get("passed")
        if type(passed) is bool:
            lines += [f"**门控{'通过' if passed else '未通过'}。**", ""]
        seeds = gate.get("per_training_seed", {})
        if isinstance(seeds, dict) and seeds:
            lines += ["| 训练种子 | Δ 宏 C | Δ HPSv2.1 |", "| --- | ---: | ---: |"]
            for seed, row in sorted(seeds.items()):
                if isinstance(row, dict):
                    lines.append(f"| {seed} | {gate_value(row.get('C'))} | {gate_value(row.get('H'))} |")
            lines.append("")
        if "mean_C" in gate:
            lines += [f"两个训练种子的平均 Δ 宏 C 为 {gate_value(gate['mean_C'])}。", ""]
        criteria = gate.get("criteria", {})
        if isinstance(criteria, dict) and criteria:
            lines += [f"按未舍入点估计判定。两种子各自 Δ 宏 C ≥ {gate_value(criteria.get('minimum_each_C'))}，"
                      f"平均 Δ 宏 C ≥ {gate_value(criteria.get('minimum_mean_C'))}，"
                      f"各自 Δ HPSv2.1 ≥ {gate_value(criteria.get('minimum_each_H'))}。", ""]
        for key, label in (("summary_sha256", "第一轮汇总"), ("audit_sha256", "第一轮审计")):
            if is_sha256(gate.get(key)):
                lines += [f"{label} SHA-256 `{gate[key]}`。", ""]
    return lines


def gate_value(value):
    return f"{value:+}" if type(value) in (int, float) else "—"


def assembly_lines(assembly):
    if assembly is None:
        return []
    teacher = assembly["teacher"]
    lines = ["## 候选图与成对覆盖", "",
             f"沿用第一轮胜出的教师 **{teacher}**。两侧均通过验真才保留，优先选共有的最早通过抽样。"
             "两侧没有共有的通过抽样时，各取最早通过图。候选抽样种子为 61911–61914。", "",
             "| 干预 | 候选对 | 双侧通过（保留率） | 同候选种子 | 不同候选种子 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for category in TARGET:
        row = assembly["categories"][category]
        total, kept = row["total_pairs"], row["both_accepted"]
        fraction = f"{kept / total:.1%}" if total else "—"
        lines.append(f"| {LABELS[category]} | {total} | {kept}（{fraction}） | {row['same_draw']} | {row['different_draw']} |")
    lines.append("")
    if exposure := assembly.get("pair_occurrences_by_draw_match"):
        lines += [f"训练清单中位置与颜色互换各曝光 {PAIRS // 2:,} 对，"
                  f"其中同候选种子 {exposure.get('same_draw', 0):,} 对、不同种子 {exposure.get('different_draw', 0):,} 对。"
                  "训练器按训练种子重新编排配对的取样次序。", ""]
    if assembly["minimums_met"] is False:
        lines += ["验真覆盖未达到组装门槛。", ""]
    caches = assembly["candidate_caches"]
    lines += [f"第一轮缓存目录 `{caches['round1']['directory']}/`。"
              f"补生成缓存 `{caches['reversal']['directory']}/`。候选与评分指纹见成对覆盖清单。 "
              "[成对覆盖清单](data/pair_coverage.json)", ""]
    return lines


def render_status(status, state, gate, missing=(), issue=None, assembly=None):
    lines = ["# EC-FLUX 第二轮 OCAT 对照运行状态", "",
             f"**状态 `{status}`（{STATES.get(status, '等待结项')}）**", "",
             "[第二轮冻结协议](PROTOCOL.md)", ""]
    if state and state["status"] != status:
        lines += [f"状态文件登记为 `{state['status']}`。", ""]
    if issue:
        lines += [f"校验信息：{issue}", ""]
    if missing:
        lines += ["## 缺少的输入", "", *(f"- `{path}`" for path in missing), ""]
    return "\n".join(lines + state_lines(state, gate) + assembly_lines(assembly)) + "\n"


def interval(estimate):
    low, high = estimate["ci95"]
    return f"{estimate['delta']:+.5f} [{low:+.5f}, {high:+.5f}]"


def score_cells(scores, *, signed=False):
    values = (scores["target"], scores["C"], scores["H"], *(scores["categories"][key] for key in CATEGORIES))
    return " | ".join(format(value, "+.5f" if signed else ".5f") for value in values)


def evidence(per_seed):
    targets = [row["target"] for row in per_seed.values()]
    positive = sum(item["delta"] > 0 for item in targets)
    intervals = sum(item["ci95"][0] > 0 for item in targets)
    hps_losses = sum(row["H"]["delta"] < 0 for row in per_seed.values())
    return (f"主终点点估计在 {positive}/2 个训练种子上为正，{intervals}/2 个条件 95% 区间完全高于零。"
            f"Pexels HPSv2.1 点估计在 {hps_losses}/2 个训练种子上下降。"
            "训练重复数为 2，跨训练种子的稳定性仍待检验。")


def render_complete(summary):
    contrast = summary["contrasts"]["OCAT-RF"]
    runs = summary["runs"]
    coverage = summary["coverage"]
    protocol = coverage["quality_protocol"]
    lines = ["# EC-FLUX 第二轮 OCAT 对照结项报告", "", "**状态 `complete`（已通过产物校验）**", "",
             "[第二轮冻结协议](PROTOCOL.md)", "",
             "RF 与 OCAT 两组均从 PruneOnly 出发，对剪枝后学生进行全参数训练。"
             "每组训练种子 561、562，各 800 步，全局批量 64、微批量 4。"
             "同种子两组按设计共用已验证的位置反转与颜色互换图像对、正配对样本和噪声/时间步计划。"
             "两组都做正配对 RF 回归。OCAT 在每个反事实微批次另用交换后的文本条件做一次批前向及反向。"
             f"每次训练均有 {IMAGES:,} 个正样本槽位，其中 {2 * PAIRS:,} 个为成对合成图槽位。"
             f"OCAT 每次训练增加 {2 * PAIRS // MICRO_BATCH:,} 个微批次的交换前向及反向（两卡合计）。", "",
             "成对图像由各自的提示词独立生成并逐张验真。即使用同一候选生成种子，"
             "两图除描述中的目标因素外仍可能在姿态、光照或构图等方面变化。", ""]
    lines += state_lines(summary["run_state"], summary["round1_gate"])
    lines += assembly_lines(summary["assembly"])
    lines += ["## 绝对得分", "",
              "每次评测使用同一组冻结的 256 条组合提示词与 200 条独立图像指纹的 Pexels 提示词。"
              "主终点为位置与属性绑定正确率的等权平均。宏 C 等权汇总四个组合类别，H 为 Pexels HPSv2.1 均值。"
              "每个训练种子的得分在生成种子 29101 和 29102 上取平均。", "",
              "| 组 | 训练种子 | 主终点 | 宏 C | HPSv2.1 | 计数 | 位置 | 属性绑定 | 多物体 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ARMS:
        for seed, row in runs[arm].items():
            lines.append(f"| {arm} | {seed} | {score_cells(row['mean_across_generation_seeds'])} |")
        lines.append(f"| {arm} | 两种子均值 | {score_cells(summary['means_across_training_seeds'][arm])} |")

    lines += ["", "## 配对效应 OCAT−RF", "", CONDITIONAL_METHOD,
              "宏 C、HPSv2.1 和四类分项均作为次要读数。",
              f"每个训练种子重采样 {summary['bootstrap']['replicates']:,} 次。", "",
              "| 训练种子 | Δ 主终点 [95%] | Δ 宏 C [95%] | Δ HPSv2.1 [95%] | Δ 计数 [95%] | Δ 位置 [95%] | Δ 属性绑定 [95%] | Δ 多物体 [95%] |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for seed, row in contrast["per_training_seed"].items():
        effects = (row["target"], row["C"], row["H"], *(row["categories"][key] for key in CATEGORIES))
        lines.append(f"| {seed} | {' | '.join(map(interval, effects))} |")
    lines += [f"| 两种子均值 | {score_cells(contrast['pooled_descriptive'], signed=True)} |", "",
              evidence(contrast["per_training_seed"]), "", "## 训练耗时", "",
              "训练会话 GPU 小时按已记录训练会话墙钟乘以卡数汇总。"
              "更新 GPU 小时按各卡更新耗时累加，含已记录的重跑更新。", "",
              "| 组 | 训练种子 | GPU 小时（来源） | 更新 GPU 小时 | 训练墙钟（小时） | 日志步耗时（秒/步，样本数） |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
    for arm in ARMS:
        for seed, row in runs[arm].items():
            time = row["time"]
            gpu = "—"
            if "gpu_hours" in time:
                basis = {"logged_sessions": "训练会话", "update_attempts": "更新尝试"}[time["gpu_basis"]]
                gpu = f"{time['gpu_hours']:.3f}（{basis}，`{time['gpu_source']}`）"
            updates = f"{time['update_gpu_hours']:.3f}" if "update_gpu_hours" in time else "—"
            if "executed_updates" in time and "update_gpu_hours" in time:
                updates += f"（{time['executed_updates']} 步）"
            wall = f"{time['wall_seconds'] / 3600:.3f}" if "wall_seconds" in time else "—"
            step = f"{time['mean_step_seconds']:.2f}（{time['logged_steps']}）" if "mean_step_seconds" in time else "—"
            lines.append(f"| {arm} | {seed} | {gpu} | {updates} | {wall} | {step} |")
    lines += ["", "## 审计与口径", "",
              "四个最终检查点的实际 SHA-256 与各自 800 步回执相符。训练指标逐行核对更新编号 0–799、优化器、"
              "合成图和交换对的曝光。相同训练种子的两组训练计划指纹与合成图步序相符。"
              "八份评测绑定相应权重、生成种子、"
              "冻结提示词及同一组 HPS、UniDet、BLIP 和代码指纹。",
              f"冻结训练数据 `{TRAIN_DATA}` 已按文件内容复核，SHA-256 为 `{summary['data_sha256']}`。"]
    counts = coverage["prompt_counts"]
    lines += ["", "组合类别提示词数为 " + "、".join(f"{LABELS[key]} {counts[key]}" for key in CATEGORIES) + "。"
              "UniDet 检测与 BLIP-VQA 给出组合代理正确率。"
              f"计数政策为 `{protocol['counting_policy']}`，仅核对提示词要求的目标标签。"
              "区间按提示词重采样，共用场景的提示词若存在相关性，区间可能偏窄。", ""]
    return "\n".join(lines)


def read_state(path, required):
    if not required and not path.exists():
        return {}
    state = read_object(path)
    status = state.get("status")
    require(isinstance(status, str) and status.strip() == status and bool(status), path, "缺少有效的 status")
    json.dumps(state, allow_nan=False)
    return state


def clear_previous_summary(path):
    if path.is_file():
        try:
            previous = read_object(path)
        except ValueError:
            return
        if previous.get("experiment") == EXPERIMENT:
            path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="round-2 output root")
    parser.add_argument("--status", type=Path, help="operator status JSON (default: ROOT/status.json, if present)")
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.bootstrap_reps < 2:
        parser.error("--bootstrap-reps must be at least 2")

    root = args.root.resolve()
    state_path = args.status if args.status is not None else root / "status.json"
    state, gate, summary, missing, issue = {}, None, None, [], None
    coverage, assembly = None, None
    try:
        if args.status is not None and not state_path.is_file():
            raise FileNotFoundError(str(state_path))
        state = read_state(state_path, args.status is not None)
        gate = state.get("round1_gate")
        status = state.get("status", "complete")
        if (root / PAIR_COVERAGE).is_file():
            try:
                coverage, assembly = read_pair_coverage(root)
                if gate is None:
                    gate = coverage.get("round1_gate")
            except (OSError, ValueError) as exc:
                if status == "complete":
                    raise
                issue = str(exc)
        if status == "complete":
            runs = {(arm, seed): Path("runs") / arm / f"seed_{seed}" for arm in ARMS for seed in TRAIN_SEEDS}
            missing = [path for path in required_paths(runs) if not (root / path).is_file()]
            if missing:
                status = "incomplete"
            else:
                if coverage is None:
                    coverage, assembly = read_pair_coverage(root)
                summary = summarize(root, runs, args.bootstrap_reps, args.bootstrap_seed, state, gate, coverage, assembly)
    except FileNotFoundError as exc:
        status, issue = "incomplete", str(exc)
    except (OSError, ValueError, OverflowError, RuntimeError) as exc:
        status, issue = "invalid", str(exc)

    root.mkdir(parents=True, exist_ok=True)
    summary_path = root / "summary.json"
    if summary is None:
        clear_previous_summary(summary_path)
        report = render_status(status, state, gate, missing, issue, assembly)
    else:
        report = render_complete(summary)
        write_report(summary_path, json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    write_report(root / "RESULTS.md", report.replace(f"{root}/", ""))
    print(f"已写入 RESULTS.md（{status}）")
    return int(status == "invalid")


if __name__ == "__main__":
    raise SystemExit(main())

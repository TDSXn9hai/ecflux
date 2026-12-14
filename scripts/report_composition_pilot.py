"""在 CPU 上校验冻结试验的汇总产物并生成中文 RESULTS.md。"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from statistics import fmean
from tempfile import NamedTemporaryFile


CATEGORIES = {
    "counting": "计数",
    "position": "空间位置",
    "attribute_binding": "属性绑定",
    "multi_object": "多物体",
}
ARMS = ("A", "B", "C", "V")
TRAIN_SEEDS = (451, 452)
GEN_SEEDS = (29101, 29102)
CONTRASTS = ("C-B", "B-A", "C-A", "V-A")
TEACHERS = ("4B", "9B", "Imago-4B")
BASELINES = {"stage5_main_pruned": "PruneOnly", "stage5_main_long": "历史 Ours-Full"}
STEPS, BATCH = 800, 64
TOTAL_SLOTS = STEPS * BATCH
SYNTHETIC_SLOTS = TOTAL_SLOTS // 5
PILOT_PER_CATEGORY, TRAIN_PER_CATEGORY = 32, 250
PROMPT_COUNTS = {**dict.fromkeys(CATEGORIES, 64), "pexels": 200}
EFFECT_COUNTS = {"C": sum(PROMPT_COUNTS[c] for c in CATEGORIES),
                 "H": PROMPT_COUNTS["pexels"], **{c: PROMPT_COUNTS[c] for c in CATEGORIES}}
MIN_COMPOSITION_GAIN, MIN_HPS_CHANGE = 0.01, -0.003
# Identifies the builder revision associated with the documented wording differences.
WORDING_REVISION_SHA256 = "05eb21fa3302f378df14822debc925d13977f317496738594c7363608e82f76f"


def require(condition, source, message):
    if not condition:
        raise ValueError(f"{source}：{message}")


def record(value, source, keys=None):
    require(isinstance(value, dict), source, "应为 JSON 对象")
    if keys is not None:
        require(value.keys() == set(keys), source, "字段缺失或超出冻结协议")
    return value


def read_json(root, relative):
    try:
        data = json.loads((root / relative).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"{relative}：文件缺失") from None
    except (OSError, ValueError):
        raise ValueError(f"{relative}：无法读取有效 JSON") from None
    return record(data, relative)


def finite(value, source):
    require(type(value) in (int, float) and math.isfinite(value), source, "应为有限数值")
    return value


def count(value, minimum, maximum, source):
    require(type(value) is int and minimum <= value <= maximum, source,
            f"应为 {minimum} 至 {maximum} 之间的整数")
    return value


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def check_close(actual, expected, source):
    require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), source,
            "数值与对应分项汇总不一致")


def metrics(value, source, *, absolute):
    value = record(value, source)
    categories = record(value.get("categories"), f"{source} categories", CATEGORIES)
    scores = {key: finite(raw, f"{source} {key}")
              for key, raw in {"C": value.get("C"), "H": value.get("H"), **categories}.items()}
    check_close(scores["C"], fmean(scores[category] for category in CATEGORIES), f"{source} C")
    if absolute:
        require(all(0 <= scores[key] <= 1 for key in ("C", *CATEGORIES)), source, "组合正确率超出 [0, 1]")
    return scores


def validate_summary(summary):
    source = "summary.json"
    require(summary.get("status") == "complete" and summary.get("missing_inputs") == []
            and summary.get("validation_issues") == [], source, "学生汇总尚未完整通过校验")
    require(summary.get("training_seeds") == list(TRAIN_SEEDS)
            and summary.get("generation_seeds") == list(GEN_SEEDS), source, "训练或生成种子不符")
    require(summary.get("progress") == {"checkpoints_present": 8, "checkpoints_expected": 8,
                                        "evaluations_valid": 16, "evaluations_expected": 16},
            source, "需要 8 份检查点和 16 份有效学生评测")
    coverage = record(summary.get("coverage"), f"{source} coverage")
    protocol = record(coverage.get("composition_protocol"), f"{source} composition_protocol")
    require(coverage.get("consistent_across_valid_evaluations") is True
            and coverage.get("prompt_counts") == PROMPT_COUNTS
            and protocol.get("counting_policy") == "target_only_v2", source, "评测覆盖或计数协议不符")
    bootstrap = record(summary.get("bootstrap"), f"{source} bootstrap")
    require(type(bootstrap.get("replicates")) is int and bootstrap["replicates"] >= 2,
            source, "bootstrap 重采样次数无效")

    runs = record(summary.get("runs"), f"{source} runs", ARMS)
    means = {}
    for arm in ARMS:
        arm_runs = record(runs[arm], f"{source} runs/{arm}", map(str, TRAIN_SEEDS))
        for seed in TRAIN_SEEDS:
            label = f"{source} runs/{arm}/{seed}"
            run = record(arm_runs[str(seed)], label)
            require(run.get("checkpoint_present") is True, label, "缺少完成检查点")
            generations = record(run.get("evaluations"), label, map(str, GEN_SEEDS))
            scores = []
            for generation in GEN_SEEDS:
                evaluation = record(generations[str(generation)], f"{label}/{generation}")
                require(evaluation.get("status") == "valid", f"{label}/{generation}", "评测尚未验收")
                scores.append(metrics(evaluation.get("scores"), f"{label}/{generation}", absolute=True))
            mean = metrics(run.get("mean_across_generation_seeds"), label, absolute=True)
            for key in mean:
                check_close(mean[key], fmean(row[key] for row in scores), f"{label} {key}")
            means[arm, seed] = mean

    contrasts = record(summary.get("contrasts"), f"{source} contrasts", CONTRASTS)
    for name in CONTRASTS:
        left, right = name.split("-")
        label = f"{source} contrasts/{name}"
        contrast = record(contrasts[name], label)
        priority = "primary" if name == "C-B" else "secondary"
        require(contrast.get("priority") == priority, label, "主次对照标记不符")
        per_seed = record(contrast.get("per_training_seed"), label, map(str, TRAIN_SEEDS))
        deltas = []
        for seed in TRAIN_SEEDS:
            seed_label = f"{label}/{seed}"
            effect = record(per_seed[str(seed)], seed_label)
            categories = record(effect.get("categories"), seed_label, CATEGORIES)
            items = {"C": effect.get("C"), "H": effect.get("H"), **categories}
            seed_deltas = {}
            for key, raw in items.items():
                item_label = f"{seed_label} {key}"
                estimate = record(raw, item_label)
                delta = finite(estimate.get("delta"), item_label)
                check_close(delta, means[left, seed][key] - means[right, seed][key], item_label)
                require(estimate.get("n_prompts") == EFFECT_COUNTS[key], item_label, "配对提示词数不符")
                interval = estimate.get("ci95")
                require(isinstance(interval, list) and len(interval) == 2, item_label, "缺少 95% 区间")
                low, high = (finite(bound, item_label) for bound in interval)
                require(low <= high and (key == "H" or -1 <= low <= high <= 1), item_label, "95% 区间不合法")
                seed_deltas[key] = delta
            deltas.append(seed_deltas)
        pooled = metrics(contrast.get("pooled_descriptive"), label, absolute=False)
        for key in pooled:
            check_close(pooled[key], fmean(row[key] for row in deltas), f"{label} {key}")
    return means


def validate_audit(audit):
    source = "audit.json"
    require(audit.get("status") == "verified", source, "审计尚未通过")
    require(audit.get("training_samples_per_run") == TOTAL_SLOTS
            and audit.get("synthetic_slots") == SYNTHETIC_SLOTS, source, "训练或合成槽位总数不符")
    keys = [f"{arm}/{seed}" for arm in ARMS for seed in TRAIN_SEEDS]
    runs = record(audit.get("runs"), f"{source} runs", keys)
    for key, value in runs.items():
        label = f"{source} runs/{key}"
        receipt = record(value, label)
        require(receipt.get("steps") == STEPS and is_sha256(receipt.get("sha256")),
                label, "缺少 800 步检查点审计回执")
    exposures = record(audit.get("category_exposures"), f"{source} category_exposures", CATEGORIES)
    for category, value in exposures.items():
        count(value, 1, SYNTHETIC_SLOTS, f"{source} {category}")
    require(sum(exposures.values()) == SYNTHETIC_SLOTS, source, "类别曝光合计与合成槽位总数不符")
    return exposures


def validate_teachers(selection):
    source = "teacher_selection.json"
    available = selection.get("available")
    require(available in (list(TEACHERS[:2]), list(TEACHERS)), source, "候选教师清单不符")
    coverage = record(selection.get("pilot_coverage"), f"{source} pilot_coverage", available)
    ranking = {}
    for teacher in available:
        label = f"{source} {teacher}"
        categories = record(coverage[teacher], label, CATEGORIES)
        for category, raw in categories.items():
            item_label = f"{label} {category}"
            item = record(raw, item_label)
            count(item.get("prompts"), PILOT_PER_CATEGORY, PILOT_PER_CATEGORY, item_label)
            any_pass = count(item.get("any"), 0, PILOT_PER_CATEGORY, f"{item_label} pass@4")
            count(item.get("first"), 0, any_pass, f"{item_label} pass@1")
        # With equal category sizes, sums preserve macro-rate ordering exactly.
        ranking[teacher] = (sum(row["any"] for row in categories.values()),
                            sum(row["first"] for row in categories.values()),
                            -TEACHERS.index(teacher))
    require(selection.get("teacher") == max(available, key=ranking.__getitem__),
            source, "胜出教师与冻结排序规则不符")


def validate_mix(mix, teacher, exposures):
    source = "data/training_mix.json"
    require(mix.get("teacher") == teacher, source, "合成教师与试选结果不符")
    require(mix.get("total_prompts") == dict.fromkeys(CATEGORIES, TRAIN_PER_CATEGORY),
            source, "完整候选池需覆盖每类 250 条提示词")
    verified = record(mix.get("verified_prompts"), f"{source} verified_prompts", CATEGORIES)
    # Counter omits categories with zero first-draw passes in the producer.
    first = record(mix.get("first_correct"), f"{source} first_correct")
    require(first.keys() <= CATEGORIES.keys(), source, "首抽覆盖含未知类别")
    for category in CATEGORIES:
        count(verified[category], 40, TRAIN_PER_CATEGORY, f"{source} {category} pass@4")
        count(first.get(category, 0), 0, verified[category], f"{source} {category} pass@1")
    used = min(verified.values())
    unique = used * len(CATEGORIES)
    count(mix.get("per_category_used"), used, used, f"{source} per_category_used")
    count(mix.get("unique_prompt_count"), unique, unique, f"{source} unique_prompt_count")
    count(mix.get("synthetic_slots"), SYNTHETIC_SLOTS, SYNTHETIC_SLOTS, f"{source} synthetic_slots")

    min_different = sum(max(0, used - first.get(category, 0)) for category in CATEGORIES)
    max_different = sum(min(used, verified[category] - first.get(category, 0)) for category in CATEGORIES)
    changed = count(mix.get("different_unique_prompts"), min_different, max_different,
                    f"{source} different_unique_prompts")
    repetitions, remainder = divmod(SYNTHETIC_SLOTS, unique)
    for category, slots in exposures.items():
        count(slots, repetitions * used, repetitions * used + min(used, remainder), f"audit.json {category} exposure")
    min_extra = max(0, remainder - (unique - changed))
    max_extra = min(remainder, changed)
    count(mix.get("different_slots"), repetitions * changed + min_extra,
          repetitions * changed + max_extra, f"{source} different_slots")


def read_baselines(root):
    baselines = {}
    for checkpoint in BASELINES:
        baselines[checkpoint] = {}
        for seed in GEN_SEEDS:
            source = f"baselines/{checkpoint}/seed_{seed}/quality.json"
            quality = read_json(root, source)
            require(type(quality.get("seed")) is int and quality["seed"] == seed, source, "生成种子不符")
            student = quality.get("student")
            require(isinstance(student, str) and Path(student).name == checkpoint
                    and is_sha256(quality.get("protocol_sha256")), source, "基线检查点标识或评测指纹无效")
            baselines[checkpoint][seed] = metrics(quality, source, absolute=True)
    return baselines


def completion_utc(root):
    try:
        latest = max((root / f"lane_{lane}_complete.json").stat().st_mtime for lane in (3, 4))
    except FileNotFoundError:
        return None
    return datetime.fromtimestamp(latest, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def passes(first, any_pass, total):
    return f"{first / total:.2%} / {any_pass / total:.2%}"


def interval(estimate):
    low, high = estimate["ci95"]
    return f"{estimate['delta']:+.5f} [{low:+.5f}, {high:+.5f}]"


def render_report(summary, means, selection, mix, exposures, baselines, completed):
    winner = selection["teacher"]
    lines = ["# EC-FLUX 组合数据与蒸馏短筛结项报告", "",
             "8 个学生训练、16 次学生评测与 4 次历史基线评测齐全，训练与配对审计已通过。"
             "本轮仅使用 GPU3（训练种子 451）和 GPU4（训练种子 452），GPU1 未参与。"]
    if completed is not None:
        lines.append(f"两路评测的最晚完成时间为 {completed}（取两路完成标记文件中较晚的修改时间）。")
    lines += ["", "## 教师与训练对照", "",
              "- **4B** 为 FLUX.2 Klein Base 4B，**9B** 为 FLUX.2 Klein Base 9B，"
              "**Imago-4B** 使用 Klein Base 4B 管线及 Imago-4B Transformer。这三者是合成图教师候选。",
              "- **V 的速度教师**固定为在线 FLUX.2 Klein Base 4B。其训练角色独立于合成图教师试选。", "",
              "四组从同一 2.891B PruneOnly 检查点出发，每组训练种子 451、452，各跑 800 步，"
              "全局批量 64、微批量 4，使用 BF16 和 AdamW8bit，关闭额外输入扰动。", "",
              "| 组 | 训练数据 | 监督目标 |", "| --- | --- | --- |",
              "| A | 全部 Pexels | 真值 RF（`noise - x0`） |",
              f"| B | 20% 槽位换为 {winner} 的首抽图 | 真值 RF |",
              "| C | 与 B 共用替换槽位、提示词及候选池，使用首张核验通过图 | 真值 RF |",
              "| V | 与 A 共用 Pexels 数据 | 在线 4B 速度场单项 |", "",
              "教师试选使用训练侧每类 32 条提示词，每条 4 张图，512px、20 步、CFG 4.0，"
              "生成种子 61911–61914。按宏 pass@4、宏 pass@1 依次比较，同分按 4B、9B、Imago-4B 排序。"
              "各单元格依次显示 pass@1 / pass@4，宏平均给四类相等权重。", "",
              "| 合成候选 | " + " | ".join(CATEGORIES.values()) + " | 宏平均 | 试选结果 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for teacher in TEACHERS:
        candidates = selection["pilot_coverage"].get(teacher)
        if candidates is None:
            lines.append(f"| {teacher} | — | — | — | — | — | 未参评（权重等待超时） |")
            continue
        values = [passes(candidates[c]["first"], candidates[c]["any"], candidates[c]["prompts"]) for c in CATEGORIES]
        macro = passes(*(sum(row[key] for row in candidates.values()) for key in ("first", "any", "prompts")))
        decision = "**选中**" if teacher == winner else "未选中"
        lines.append(f"| {teacher} | {' | '.join(values)} | {macro} | {decision} |")

    slots, changed = mix["synthetic_slots"], mix["different_slots"]
    kept, used = mix["unique_prompt_count"], mix["per_category_used"]
    lines += ["", "## 合成数据覆盖", "",
              f"B、C 每次训练各有 {slots:,}/{TOTAL_SLOTS:,} 个合成槽位（{slots / TOTAL_SLOTS:.2%}）。"
              f"从至少有一张通过图的提示词中等量抽取，两组共用 {kept:,} 条入选提示词，每类 {used} 条。"
              "同一合成图可在不同槽位重复出现。", "",
              f"C 相对 B 实际换图 {changed:,} 个槽位，占合成槽位 {changed / slots:.2%}、"
              f"占全训练槽位 {changed / TOTAL_SLOTS:.2%}，涉及 {mix['different_unique_prompts']:,} 条不同提示词。"
              "换图按配对槽位的候选图 ID 是否变化计数。", "",
              "| 类别 | 全池提示词 | pass@1 | pass@4 | 无通过图 | 因等量抽取未用 | 入选提示词 | 合成槽位 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for category, label in CATEGORIES.items():
        total = mix["total_prompts"][category]
        first = mix["first_correct"].get(category, 0)
        verified = mix["verified_prompts"][category]
        lines.append(f"| {label} | {total} | {first}（{first / total:.2%}） | {verified}（{verified / total:.2%}） | "
                     f"{total - verified} | {verified - used} | {used} | {exposures[category]:,} |")
    total = sum(mix["total_prompts"].values())
    first = sum(mix["first_correct"].values())
    verified = sum(mix["verified_prompts"].values())
    lines.append(f"| 合计 | {total:,} | {first:,}（{first / total:.2%}） | {verified:,}（{verified / total:.2%}） | "
                 f"{total - verified:,} | {verified - kept:,} | {kept:,} | {slots:,} |")

    lines += ["", "## 学生与历史基线的绝对得分", "",
              "C 为 256 条独立确认提示词上四类组合正确率的等权平均。H 为另留的 200 条 Pexels 提示词上的 HPSv2.1 均值。"
              "每个学生与历史检查点均使用生成种子 29101、29102。", "",
              "| 组 | 训练种子 | C | HPSv2.1 |", "| --- | --- | ---: | ---: |"]
    for arm in ARMS:
        rows = [means[arm, seed] for seed in TRAIN_SEEDS]
        for seed, row in zip(TRAIN_SEEDS, rows):
            lines.append(f"| {arm} | {seed} | {row['C']:.5f} | {row['H']:.5f} |")
        average_c, average_h = (fmean(row[key] for row in rows) for key in ("C", "H"))
        lines.append(f"| {arm} | 两种子均值 | {average_c:.5f} | {average_h:.5f} |")

    lines += ["", "历史基线复评按两个生成种子等权聚合。", "",
              "| 历史检查点 | 29101 C / HPS | 29102 C / HPS | 平均 C | 平均 HPSv2.1 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for checkpoint, label in BASELINES.items():
        rows = [baselines[checkpoint][seed] for seed in GEN_SEEDS]
        by_seed = " | ".join(f"{row['C']:.5f} / {row['H']:.5f}" for row in rows)
        average_c, average_h = (fmean(row[key] for row in rows) for key in ("C", "H"))
        lines.append(f"| {label}（`{checkpoint}`） | {by_seed} | {average_c:.5f} | {average_h:.5f} |")

    contrasts = summary["contrasts"]
    primary = contrasts["C-B"]
    lines += ["", "## 成对效应与冻结判定", "",
              "每个训练种子内，先对同提示词、同生成种子的组间差取两个生成种子的均值，"
              f"再按提示词在各类别内及 Pexels 层内有放回重采样 {summary['bootstrap']['replicates']:,} 次。"
              "方括号内为百分位 95% 区间。两训练种子均值为描述量。", "",
              "| 对照 | 训练种子 | ΔC [95% 区间] | ΔHPSv2.1 [95% 区间] |",
              "| --- | --- | ---: | ---: |"]
    for name in CONTRASTS:
        contrast = contrasts[name]
        label = name.replace("-", "−") + ("（主）" if name == "C-B" else "（次）")
        for seed in TRAIN_SEEDS:
            result = contrast["per_training_seed"][str(seed)]
            lines.append(f"| {label} | {seed} | {interval(result['C'])} | {interval(result['H'])} |")
        avg = contrast["pooled_descriptive"]
        lines.append(f"| {label} | 两种子均值 | {avg['C']:+.5f} | {avg['H']:+.5f} |")

    seed_451, seed_452 = (primary["per_training_seed"][str(seed)] for seed in TRAIN_SEEDS)
    pooled = primary["pooled_descriptive"]
    lines += ["", "### C−B 按类别", "",
              "| 类别 | 451 ΔC [95% 区间] | 452 ΔC [95% 区间] | 两种子均值 ΔC |",
              "| --- | ---: | ---: | ---: |"]
    for category, label in CATEGORIES.items():
        lines.append(f"| {label} | {interval(seed_451['categories'][category])} | "
                     f"{interval(seed_452['categories'][category])} | {pooled['categories'][category]:+.5f} |")

    checks = (
        ("两个训练种子的 ΔC 均 ≥ 0", [seed_451["C"]["delta"], seed_452["C"]["delta"]], 0),
        (f"两训练种子平均 ΔC ≥ {MIN_COMPOSITION_GAIN:.2f}", [pooled["C"]], MIN_COMPOSITION_GAIN),
        (f"两个训练种子的 ΔHPSv2.1 均 ≥ {MIN_HPS_CHANGE:.3f}",
         [seed_451["H"]["delta"], seed_452["H"]["delta"]], MIN_HPS_CHANGE),
    )
    lines += ["", "### C−B 冻结规则", "", "按未舍入的点估计判定，三个条件须同时通过。", "",
              "| 条件 | 观测值（双值按 451、452 排列） | 判定 |", "| --- | ---: | --- |"]
    met_all = True
    for rule, values, minimum in checks:
        passed = all(value >= minimum for value in values)
        met_all &= passed
        observed = " / ".join(f"{value:+.8f}" for value in values)
        lines.append(f"| {rule} | {observed} | {'通过' if passed else '未通过'} |")
    verdict = "达到" if met_all else "未达到"
    lines += ["", f"**C−B {verdict}预设短筛门槛。**", "", "## 提示词来源与复现", "",
              "以 `prompts/manifest.json` 及其登记的冻结 JSONL 为准。复现时直接使用 `prompts/train.jsonl` 和"
              " `prompts/eval_256.jsonl`，用 `files` 中的校验和核对文件，原生成器指纹见 `builder_sha256`。", "",
              "据生成器版本说明，`scripts/prepare_composition_pilot.py` 在首次冻结后微调了提示词措辞。"
              f"以微调版（SHA-256 `{WORDING_REVISION_SHA256}`）重建会有 188 条训练提示词和 70 条评测提示词的字符串不同，"
              "所有非提示词字段及场景 ID 均保持一致。", "",
              "## 解释限制", "",
              "- 组合正确率是由 UniDet 检测框和 BLIP-VQA 颜色判断得到的代理指标。"
              "`target_only_v2` 仅核对目标标签计数，无法确认图中是否有额外物体，检测漏检、误检和颜色判答均会影响得分。",
              "- 教师候选打分、合成图核验和学生确认共用同源自动评价器，独立确认提示词上的收益仍可能受该评价器的偏好影响。",
              "- 教师试选每类仅 32 条提示词，学生确认每类仅 64 条，且每组仅有两个训练种子。"
              "区间仅反映给定训练对和固定生成种子下的提示词抽样变异。"
              "教师与学生各自使用预先固定的生成种子，结论对其他生成种子的稳定性仍待验证。",
              "- 部分确认提示词在不同变体间共享场景对，表现可能相关。冻结 bootstrap 在类别内按提示词重采样，"
              "场景对内的相关性可能使区间偏窄。", ""]
    return "\n".join(lines)


def write_atomic(path, text):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".RESULTS.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def geneval_section(root, audit):
    source = "geneval/results.json"
    if not (root / source).is_file():
        return ""
    result = read_json(root, source)
    require(result.get("status") == "complete" and result.get("coverage", {}).get("images_total") == 1024,
            source, "GenEval 子集的评测不完整")
    tags = ("counting", "position", "two_object", "color_attr")
    lines = ["", "## GenEval 独立复核", "",
             "使用经典 GenEval 的计数、空间位置、双物体及颜色绑定各 16 条提示词，每条四张。"
             "通过上游 Mask2Former 和 CLIP 规则评分，覆盖两个训练种子的 B 与 C。"
             "下面的宏平均等权汇总所选四类，评测范围为 64 条提示词。", "",
             "| 训练种子 | B 宏平均 | C 宏平均 | Δ宏平均 | Δ计数 | Δ位置 | Δ双物体 | Δ颜色绑定 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for seed in TRAIN_SEEDS:
        b, c = (result["runs"][f"{arm}/{seed}"] for arm in ("B", "C"))
        for arm, run in (("B", b), ("C", c)):
            require(run["checkpoint_sha256"] == audit["runs"][f"{arm}/{seed}"]["sha256"],
                    source, "权重指纹与主实验审计不符")
        paired = result["paired_by_training_seed"][str(seed)]["delta_C_minus_B"]
        values = " | ".join(f"{paired['categories'][tag]:+.5f}" for tag in tags)
        lines.append(f"| {seed} | {b['macro']:.5f} | {c['macro']:.5f} | {paired['macro']:+.5f} | {values} |")
    pooled = result["descriptive_delta_C_minus_B"]
    values = " | ".join(f"{pooled['categories'][tag]:+.5f}" for tag in tags)
    lines += [f"| 两种子均值 | | | {pooled['macro']:+.5f} | {values} |", "",
              "抽样协议、逐图得分及指纹见 `geneval/`。", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, metavar="OUTPUT", help="冻结试验输出目录")
    root = parser.parse_args(argv).root
    try:
        summary = read_json(root, "summary.json")
        means = validate_summary(summary)
        audit = read_json(root, "audit.json")
        exposures = validate_audit(audit)
        selection = read_json(root, "teacher_selection.json")
        validate_teachers(selection)
        mix = read_json(root, "data/training_mix.json")
        validate_mix(mix, selection["teacher"], exposures)
        baselines = read_baselines(root)
        report = render_report(summary, means, selection, mix, exposures, baselines, completion_utc(root))
        write_atomic(root / "RESULTS.md", report + geneval_section(root, audit))
    except ValueError as exc:
        parser.exit(1, f"未写入 RESULTS.md：{exc}\n")
    except (OSError, OverflowError):
        parser.exit(1, "未写入 RESULTS.md：文件操作失败或数值超出可处理范围\n")
    print("已写入 RESULTS.md")


if __name__ == "__main__":
    main()

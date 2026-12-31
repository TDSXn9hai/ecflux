"""Aggregate the fixed Stage 7 gradient comparisons from completed training runs.

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 .venv/bin/python -B scripts/stage7_gradient_summary.py
"""

import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import re
from statistics import median

if __package__:
    from . import stage7_gradient_report as gr
else:
    import stage7_gradient_report as gr


PROBE = "x_embedder.weight"
TERMS = {"hid": "H", "attn": "A"}
LEGACY_KINDS = {"hid": "cos", "attn": "fro"}
NEW_KINDS = {"hid": "relations", "attn": "spatial"}
FIELDS = (
    "teacher", "data", "steps", "seed", "step", "param", "phase", "arm", "run", "term", "kind",
    "w_vel", "w_term", "norm_vel", "norm_term", "ratio_to_vel", "cos_vel", "projection_to_vel",
    "cos_hid_attn", "included",
)


@dataclass(frozen=True)
class Panel:
    teacher: str
    data: str
    steps: int
    seeds: tuple
    hid: tuple
    attn: tuple

    @property
    def arms(self):
        return tuple(dict.fromkeys(self.hid + self.attn))

    @property
    def schedule(self):
        # stage7_train.command uses zero-based optimizer steps.
        n = self.steps
        return [0, 3 * n // 16, 3 * n // 8, 5 * n // 8, 13 * n // 16, n - 1]

    @property
    def ramp_end(self):
        return 5 * self.steps // 8

    @property
    def title(self):
        data = "真实" if self.data == "real" else "混合"
        return f"{self.teacher} {data} · {self.steps} 步"


# Only arms that actually optimize the relevant auxiliary loss. V is measured
# inside each arm. In particular, a separate velocity-only run is no denominator.
PANELS = (
    Panel("9B", "real", 800, (681, 682), ("legacy", "new"), ("legacy", "new")),
    Panel("4B", "mix", 800, (681, 682), ("n4_mix", "h4_mix"), ("n4_mix", "a4_mix")),
    Panel("4B", "mix", 2400, (683, 684), ("n4_mix",), ("n4_mix",)),
)


def require(mapping, **expected):
    for key, value in expected.items():
        actual = mapping[key]
        if actual != value or isinstance(actual, bool) != isinstance(value, bool):
            raise ValueError(f"unexpected {key}={actual!r}")


def check_config(config, panel, arm, seed):
    """Check the fixed design before using names as pairing keys."""
    d, data = config["distill"], config["data"]
    mix = panel.data == "mix"
    require(config, seed=seed, student="outputs/stage5_apra/main/pruned",
            timesteps={"mode": "uniform", "shift": 1.0})
    require(config["train"], max_steps=panel.steps, paired_order=True, micro_batch_size=4, global_batch_size=64)
    require(config["paths"], teacher_pipeline=f"weights/FLUX.2-klein-base-{panel.teacher}")
    require(config["teacher"], mode="online",
            embeds_key="prompt_embeds" if panel.teacher == "4B" else "teacher_prompt_embeds")
    require(data, mode="cache", cache_dirs=[f"data/cache/stage7_{s}" for s in ("AB" if mix else "A")],
            resolution=512, max_sequence_length=512, mix_ratios=None, max_samples=None)
    if data.get("fixed_mix_seed") != (20261228 if mix else None):
        raise ValueError("unexpected fixed_mix_seed")
    legacy = arm == "legacy"
    kinds = LEGACY_KINDS if legacy else NEW_KINDS
    require(d, robust=False, use_vel=True, use_hid=arm in panel.hid, use_attn=arm in panel.attn,
            hidden_kind=kinds["hid"], attn_kind=kinds["attn"], lambda_gt=0, lambda_vel=1,
            lambda_hid=.5 if legacy else .1, lambda_attn=.1 if legacy else .12,
            progressive=True, ramp_start=panel.steps // 8, ramp_end=panel.ramp_end,
            student_hidden_layers=["double:3", "double:4", "single:11"], teacher_hidden_layers="auto",
            attn_k=2, attn_head_mode="mean", attn_reduction="mean", attn_query_stride=2)
    probe = d["grad_diagnostics"]
    if (probe.get("params", [PROBE]) != [PROBE] or probe["steps"] != panel.schedule
            or any(type(s) is not int for s in probe["steps"])):
        raise ValueError("probe or diagnostic schedule mismatch")
    return d


def load_run(root, panel, arm, seed):
    name = f"{arm}_s{seed}_{panel.steps}"
    folder = root / "train" / name
    issues = []
    run = dict(name=name, expected=panel.schedule, accepted=[], inactive=[], issues=issues)
    source = "complete.json"
    try:
        receipt = json.loads((folder / source).read_text(encoding="utf-8"))
        last = gr.STEP.search(receipt["last_step"])
        if (not last or int(last[1]) != panel.steps - 1
                or not re.fullmatch("[0-9a-f]{64}", receipt["sha256"])):
            raise ValueError("invalid final step or SHA-256")
        # Match stage7_train.run_checked without opening multi-GB weights.
        source = "final"
        model = folder / source / "model.safetensors"
        if (not model.is_file() or model.stat().st_size <= 5_000_000_000
                or not (folder / source / "prune_spec.json").is_file()):
            raise ValueError("missing or incomplete final checkpoint")
        source = "run_config.json"
        config = (folder / source).read_bytes()
        d = check_config(json.loads(config)["config"], panel, arm, seed)
        source = "complete.json"
        gr.check_loss(last[2], panel.steps - 1, d)
        run.update(weight_sha256=receipt["sha256"], config_sha256=hashlib.sha256(config).hexdigest())
        source = "grad_diagnostics.jsonl"
        path = folder / source
        run["diagnostics_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        # Reuse the single-comparison tool's weight, status, norm, cosine and
        # duplicate checks. An out-of-budget record is unscheduled, not a cutoff.
        records = gr.read_steps(path, set(panel.schedule), math.inf, d, issues, gradient=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
        issues.append(f"{source} {exc}")
        return run, {}

    for step, g in list(records.items()):
        if any(type(g[k]) is not int for k in ("rank", "microbatch")):
            issues.append(f"invalid rank or microbatch at step {step}")
            del records[step]
    missing = sorted(set(panel.schedule) - records.keys())
    if missing:
        issues.append(f"missing or invalid steps {missing}")
    run["accepted"] = sorted(records)
    run["inactive"] = [s for s in run["accepted"] if not any(records[s]["weights"][t] for t in TERMS)]
    return run, records


def point(panel, seed, step, arm, term, g, included):
    ratio = g["ratio_to_vel"][term]
    cosine = g["cos"][f"vel_{term}"]
    kind = (LEGACY_KINDS if arm == "legacy" else NEW_KINDS)[term]
    return dict(teacher=panel.teacher, data=panel.data, steps=panel.steps, seed=seed, step=step,
                param=g["params"][0], phase="full" if step >= panel.ramp_end else "ramp",
                arm=arm, run=f"{arm}_s{seed}_{panel.steps}", term=term, kind=kind,
                w_vel=g["weights"]["vel"], w_term=g["weights"][term],
                norm_vel=g["norm"]["vel"], norm_term=g["norm"][term],
                ratio_to_vel=ratio, cos_vel=cosine, projection_to_vel=ratio * cosine,
                cos_hid_attn=g["cos"]["hid_attn"], included=included)


def summarize(rows, expected):
    """Keep coverage even when a planned set of observations is incomplete."""
    result = dict(n=len(rows), expected=expected)
    if len(rows) == expected and rows:
        ratios = [p["ratio_to_vel"] for p in rows]
        cosines = [p["cos_vel"] for p in rows]
        result.update(median_ratio_to_vel=median(ratios), ratio_range=[min(ratios), max(ratios)],
                      median_cos_vel=median(cosines), cos_range=[min(cosines), max(cosines)],
                      negative_cos=sum(c < 0 for c in cosines),
                      min_projection_to_vel=min(p["projection_to_vel"] for p in rows))
    return result


def compare(by_arm, left, right, expected):
    """Differences between matched observations, never differences of medians."""
    def keyed(arm):
        return {(p["seed"], p["step"], p["param"]): p for p in by_arm[arm]}

    a, b = keyed(left), keyed(right)
    keys = sorted(a.keys() & b.keys())
    result = dict(left=left, right=right, n=len(keys), expected=expected)
    if len(keys) == expected:
        for metric in ("ratio_to_vel", "cos_vel"):
            diffs = [a[k][metric] - b[k][metric] for k in keys]
            result[metric] = dict(median_delta=median(diffs), median_abs_delta=median(map(abs, diffs)),
                                  lower=sum(x < 0 for x in diffs), higher=sum(x > 0 for x in diffs))
    return result


def build_report(root=gr.ROOT):
    runs, rows, stats, issues, comparisons = [], [], [], [], {}
    for panel in PANELS:
        panel_rows = []
        for seed in panel.seeds:
            gradients = {}
            for arm in panel.arms:
                run, gradients[arm] = load_run(Path(root), panel, arm, seed)
                runs.append(run)
                issues.extend(f"{run['name']} {msg}" for msg in run["issues"])
            for step in panel.schedule[1:]:
                for term in TERMS:
                    # Pair separately: a missing h4 observation cannot delete a valid A comparison.
                    arms = getattr(panel, term)
                    present = {a: gradients[a][step] for a in arms if step in gradients[a]
                               and gradients[a][step]["ratio_to_vel"][term] is not None}
                    for arm, g in present.items():
                        panel_rows.append(point(panel, seed, step, arm, term, g, len(present) == len(arms)))
        rows.extend(panel_rows)
        n = len(panel.schedule) - 1
        n_full = sum(s >= panel.ramp_end for s in panel.schedule)
        for term in TERMS:
            arms = getattr(panel, term)
            by_arm = {arm: [] for arm in arms}
            for p in panel_rows:
                if p["term"] == term and p["included"]:
                    by_arm[p["arm"]].append(p)
            if len(arms) == 2:
                # Use the new three-loss recipe as the left side in both comparisons.
                left, right = ("new", "legacy") if panel.teacher == "9B" else arms
                comparisons[f"{panel.teacher}_{panel.data}_{panel.steps}_{term}"] = compare(
                    by_arm, left, right, n * len(panel.seeds))
            for arm, sample in by_arm.items():
                full = [p for p in sample if p["phase"] == "full"]
                stats.append(dict(panel=panel.title, steps=panel.steps, arm=arm, term=term,
                                  by_seed={str(s): summarize([p for p in sample if p["seed"] == s], n)
                                           for s in panel.seeds},
                                  active=summarize(sample, n * len(panel.seeds)),
                                  full=summarize(full, n_full * len(panel.seeds))))
    return dict(status="incomplete" if issues else "complete", issues=issues, param=PROBE,
                runs=runs, stats=stats, comparisons=comparisons, rows=rows)


def stat_cell(stat):
    if "negative_cos" not in stat:
        return f"缺（{stat['n']}/{stat['expected']}）"
    return (f"{stat['median_ratio_to_vel']:.3%} · {stat['median_cos_vel']:+.4f} · "
            f"{stat['negative_cos']}/{stat['n']}")


def findings(report):
    pairs = report["comparisons"]
    h, a = (pairs[f"9B_real_800_{t}"] for t in TERMS)
    h4, a4 = (pairs[f"4B_mix_800_{t}"] for t in TERMS)
    long = {s["term"]: s["active"] for s in report["stats"] if s["steps"] == 2400}
    return [
        "**隐藏关系和空间注意力在所有启用它们的采样点都有非零梯度。** "
        "各项与速度场的方向关系随配方和采样点变化。", "",
        f"- 9B 真实数据的 {h['n']} 个配对点中，新版 H/V 比旧版低 {h['ratio_to_vel']['lower']} 次，"
        f"cos(V,H) 更高 {h['cos_vel']['higher']} 次。新版 A/V 更高 {a['ratio_to_vel']['higher']} 次。",
        f"- 4B 混合短训逐点比较三级与对应单项。H/V、A/V 的绝对差中位数分别为 "
        f"{100*h4['ratio_to_vel']['median_abs_delta']:.3f}、{100*a4['ratio_to_vel']['median_abs_delta']:.3f} "
        f"个百分点，余弦的绝对差中位数分别为 {h4['cos_vel']['median_abs_delta']:.4f}、"
        f"{a4['cos_vel']['median_abs_delta']:.4f}。",
        f"- 4B 混合长训中，H 与 V 的余弦为负 {long['hid']['negative_cos']}/{long['hid']['n']} 次，"
        f"A 与 V 为负 {long['attn']['negative_cos']}/{long['attn']['n']} 次。"
        f"A 沿 V 方向的最小相对投影为 {long['attn']['min_projection_to_vel']:+.3%}。", "",
    ]


def markdown(report):
    runs, rows = report["runs"], report["rows"]
    lines = [
        "# Stage 7 多级蒸馏的局部梯度", "",
        f"完成回执、最终文件和配置通过检查的训练共 {sum('weight_sha256' in r for r in runs)}/{len(runs)} 组，"
        f"有效诊断 {sum(len(r['accepted']) for r in runs)} 条，"
        f"其中 {sum(len(r['inactive']) for r in runs)} 条两项辅助权重均为零，已排除。"
        f"保留 {len(rows)} 个有效辅助项观测，{sum(p['included'] for p in rows)} 个进入对齐表。", "",
        f"探测学生 `{PROBE}`，仅取 rank 0 首个微批（4/64），在缩放、累积、跨卡归约、裁剪和更新前测量。"
        "V 为速度场，H 为隐藏项，A 为注意力项。", "",
        "H/V、A/V 为权重后梯度范数比。短训只比较同教师、数据、预算、种子、步号和探测参数的共同有效点。"
        "长训按种子分别观测。稀疏点不能代表训练全程均值。", "",
    ]
    if report["issues"]:
        lines += ["**数据不完整。** 缺失观测不补零、不插值。下列问题涉及的统计按实际覆盖标记。", ""]
        lines += [f"- `{issue}`" for issue in report["issues"]]
        lines.append("")
    else:
        lines += findings(report)
    lines += [
        "## 梯度大小与方向", "",
        "统计单元格按 **范数比 R · 与 V 的余弦 C · 负余弦次数/点数** 排列。前两项分别取中位数。"
        "合并列将两种子的采样点等权排列。", "",
        "| 教师与预算 | 组 | 项 | 种子 681（长训 683） | 种子 682（长训 684） | 全部活动点 | 达到满权重后（含当步） | 最小相对投影 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for stat in report["stats"]:
        cells = [stat_cell(x) for x in (*stat["by_seed"].values(), stat["active"], stat["full"])]
        proj = stat["active"].get("min_projection_to_vel")
        cells.append("缺" if proj is None else f"{proj:+.3%}")
        lines.append(f"| {stat['panel']} | `{stat['arm']}` | {TERMS[stat['term']]} | " + " | ".join(cells) + " |")
    lines += [
        "", "对每个损失项 i，取 `gᵢ = ∇θ(wᵢ Lᵢ)`。原记录已含权重。"
        "`R = ‖gᵢ‖₂ / ‖gᵥ‖₂`，分母来自同一训练、同一步、同一微批的 V。"
        "`C = ⟨gᵢ,gᵥ⟩ / (‖gᵢ‖₂ ‖gᵥ‖₂)`。负数按未舍入的 C < 0 计数。", "",
        "非零范数说明该微批的辅助损失对探测参数产生了梯度。负余弦提示局部方向冲突，接近零表示近正交。"
        "相对投影 `R × C = ⟨gᵢ,gᵥ⟩ / ‖gᵥ‖₂²` 衡量沿 V 方向的分量。末列取全部活动点中的最小值，"
        "可区分频繁微弱反向和单点较强反向。它不能量化实际优化器更新或损失变化。", "",
        "## 按种子和训练步对齐的明细", "",
        "每格为 **R · C**。HA 列为同次诊断的 cos(H,A)。步号从 0 起算。"
        "权重倍率从预算的 1/8 到 5/8 线性升至 1。短训按项配对，缺任一侧则该项双方均标缺。", "",
    ]
    index = {(p["steps"], p["seed"], p["step"], p["arm"], p["term"]): p for p in rows if p["included"]}
    for panel in PANELS:
        cols = [(a, t) for t in TERMS for a in getattr(panel, t)]
        joint = [a for a in panel.hid if a in panel.attn]
        headers = [f"{a} {TERMS[t]}" for a, t in cols] + [f"{a} HA" for a in joint]
        lines += [f"### {panel.title}", "", "| 种子 | 步 | 倍率 | " + " | ".join(headers) + " |",
                  "|---:|---:|---:|" + "---:|" * len(headers)]
        for seed in panel.seeds:
            for step in panel.schedule[1:]:
                scale = min(1., (step - panel.steps // 8) / (panel.steps // 2))
                points = {(a, t): index.get((panel.steps, seed, step, a, t)) for a, t in cols}
                cells = [f"{p['ratio_to_vel']:.3%} · {p['cos_vel']:+.4f}" if p else "缺"
                         for p in points.values()]
                for a in joint:
                    h, attn = points[a, "hid"], points[a, "attn"]
                    cells.append(f"{h['cos_hid_attn']:+.4f}" if h and attn else "缺")
                lines.append(f"| {seed} | {step} | {scale:g} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "## 对照与边界", "",
        "- `legacy` 的 H 为投影后逐词元余弦距离，A 为头平均注意力的平方差，满权重分别为 0.50、0.10。"
        "`new` 和 `n4_mix` 对齐局部隐藏关系（位置对余弦的均方误差）和有效词元的空间注意力分布"
        "（平方 Hellinger 距离），满权重分别为 0.10、0.12。`h4_mix`、`a4_mix` 分别只加 H、A。V 权重均为 1。",
        "- 旧版与新版同时改了损失定义和权重。配对控制了抽样顺序，训练轨迹和当步参数仍有差异。"
        "每个种子仅计划 5 个活动点，含递增期 2 点和满权重 3 点，同一训练内的观测相关。"
        "长短训种子和预算均不同。无法据此推断全模型梯度、因果收益或生成质量。",
        "- 输入为 `train/<组>_s<种子>_<预算>/` 下的 `complete.json`、`run_config.json`、"
        "`grad_diagnostics.jsonl`。核对末步、最终模型大小和剪枝配置存在性，权重 SHA-256 取自回执，未重读模型。"
        "口径依据 `ecflux/distill/` 下的 `losses.py`、`diagnostics.py`、`relations.py` 和 `trainer.py`。",
        "- 仅使用符合日程、权重为正、状态 ok、范数有限且大于零、余弦有效的诊断。重复步整步剔除，"
        "异常或零梯度会列入问题。仅在对应列的计划点齐全时计算统计。"
        "`summary.csv` 与 JSON 的 rows 每行一个活动项，未配齐的观测标为 included=false。"
        "同一诊断的 HA 在两项中重复，单项时为空。JSON 另存覆盖、输入摘要及统计。"
        "comparisons 在同一步、种子和参数上按 left 减 right，再汇总逐点差，范数比保留小数。", "",
        "复现命令为 `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 .venv/bin/python -B scripts/stage7_gradient_summary.py`。",
    ]
    return "\n".join(lines) + "\n"


def render(report):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(report["rows"])
    return {"summary.md": markdown(report), "summary.csv": stream.getvalue(),
            "summary.json": json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"}


def main():
    report = build_report()
    out = gr.ROOT / "gradients"
    for name, text in render(report).items():
        (out / name).write_text(text, encoding="utf-8")
    print(report["status"], len(report["rows"]), "active observations", out / "summary.md")
    return int(bool(report["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())

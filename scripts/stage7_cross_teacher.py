"""CPU-only post-hoc alignment summaries for the same students under two evaluation teachers.

CUDA_VISIBLE_DEVICES='' .venv/bin/python -B scripts/stage7_cross_teacher.py --out /tmp/cross_teacher
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

import numpy as np

# stage7_alignment_stats imports its siblings by name.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage7_alignment_stats as stats  # noqa: E402


HOLDOUT = stats.ROOT / "data/composition_followup/hps_holdout.jsonl"
N = 200
BOOTSTRAP_SEED = 73211  # Fixed inside stage7_alignment_stats.paired.
TEACHERS = (4, 9)
METRICS = ("vel_mse", "hid_sum", "attn_sum", "rf_mse")
SHORT = ("a4_mix-v4_mix", "n4_mix-v4_mix")
PLAN = (
    ("主比较", 800, (681, 682), SHORT),
    ("主比较", 800, (685, 686), SHORT),
    ("主比较", 2400, (683, 684), ("n4_mix-v4_mix", "rn4_mix-rv4_mix", "capp31_mix-capp_mix")),
    ("补充比较", 800, (681, 682), ("new-vel", "new_mix-vel_mix", "n4-v4")),
)
NOTE = (
    "这是事后统计。4B、9B 分别作为评估教师，只在同一教师内解释学生配方差值，不跨教师比较绝对数值。"
    "rf_mse 衡量学生相对真实流匹配目标的误差，目标与教师无关，重复列出不构成两份独立证据。"
)


def local_path(value):
    text = str(value)
    if not text or urlsplit(text).scheme or text.startswith(("//", "\\\\")):
        raise ValueError(f"仅接受本地路径 {text!r}")
    return Path(value)


def input_paths(row):
    folder = Path("alignment") / f"t{row['teacher']}"
    return [[folder / f"{arm}_s{seed}_{row['steps']}.jsonl" for seed in row["seeds"]]
            for arm in row["pair"].split("-")]


def load_runs(root, paths, holdout):
    source = holdout.read_bytes()
    originals = [json.loads(line) for line in source.splitlines()]
    if len(originals) != N or len({r["image_sha256"] for r in originals}) != N:
        raise ValueError(f"{holdout} 应有 {N} 张不同的留出图")
    digest = hashlib.sha256(source).hexdigest()
    shared, models, runs = {}, {}, {}
    for relative in sorted(paths):
        path = root / relative
        # Teacher weights and layer mappings differ. Keep values()'s checks local to each teacher.
        meta = shared.setdefault(path.parent.name, {"source_sha256": digest})
        try:
            runs[relative] = stats.values(path.parent, path.stem, originals, meta)
            # values() checks the model digest throughout a file. Also bind it across teachers.
            with path.open(encoding="utf-8") as stream:
                model = json.loads(stream.readline())["model_sha256"]
            if not model or models.setdefault(path.stem, model) != model:
                raise ValueError("学生 model_sha256 不一致")
        except (KeyError, ValueError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError(f"{path} {exc}") from exc
    if len(shared) == 2:
        left, right = shared.values()
        if any(left[k] != right[k] for k in ("cache_manifest_sha256", *range(N))):
            raise ValueError("两位评估教师使用的留出图缓存不一致")
    return runs


def build_report(root=stats.OUT, holdout=HOLDOUT, *, allow_partial=False, draws=10_000):
    root, holdout = local_path(root), local_path(holdout)
    rows = [dict(teacher=teacher, role=role, steps=steps, seeds=list(seeds), pair=pair)
            for teacher in TEACHERS for role, steps, seeds, pairs in PLAN for pair in pairs]
    paths = {path for row in rows for arm in input_paths(row) for path in arm}
    missing = {path for path in paths if not (root / path).exists()}
    if missing and not allow_partial:
        raise FileNotFoundError("缺失配对输入\n" + "\n".join(map(str, sorted(missing))))

    # A preview tolerates absent files only. Validate every available JSONL, even in incomplete groups.
    runs = load_runs(root, paths - missing, holdout)
    for row in rows:
        arms = input_paths(row)
        row["missing"] = [str(path) for arm in arms for path in arm if path in missing]
        if row["missing"]:
            row["results"] = None
            continue
        candidate, reference = (np.stack([runs[path] for path in arm]) for arm in arms)
        results = stats.paired(candidate, reference, draws=draws)
        for metric in results.values():
            ref = metric["reference"]
            metric["relative_pct"] = 100 * metric["delta"] / ref if ref else None
        row["results"] = {key: results[key] for key in METRICS}

    method = (
        "差值为左侧均值减右侧均值，负值表示损失下降。相对变化为差值除以右侧均值乘 100%，右侧为零时未定义。"
        f"每张图内对两个固定训练种子和噪声档 t = {'、'.join(map(str, stats.TIMES))} 等权平均。"
        f"按 {N} 张留出图配对重抽 {draws:,} 次（种子 {BOOTSTRAP_SEED}）。"
        "95% CI 为原单位有符号差值的百分位区间，不反映训练方差，未校正多重比较。"
    )
    return dict(n=N, t=list(stats.TIMES), draws=draws, bootstrap_seed=BOOTSTRAP_SEED, note=NOTE, method=method,
                complete=not missing, missing=sorted(map(str, missing)), comparisons=rows)


def markdown(report):
    rows = report["comparisons"]
    done = sum(row["results"] is not None for row in rows)
    lines = ["# Stage 7 学生配方的教师内配对差值", "", report["note"], "", report["method"], "",
             "JSON 中 `by_seed` 和 `by_time` 分别按各行 `seeds` 和全局 `t` 的顺序保留差值。"]
    if not report["complete"]:
        lines.extend(["", f"**开发预览 · 已完成 {done}/{len(rows)} 项**。缺项不补零，不以单种子代替双种子。"
                      "缺失文件见 JSON 的 `missing`。"])
    for teacher in TEACHERS:
        lines.extend(["", f"## {teacher}B 评估教师"])
        for role in ("主比较", "补充比较"):
            lines.extend(["", f"### {role}", "",
                          "| 步数 · 种子 | 学生配方（左−右） | 指标 | 左均值 | 右均值 | 相对变化 | 绝对差 [95% CI] |",
                          "|---|---|---|---:|---:|---:|---:|"])
            for row in rows:
                if row["teacher"] != teacher or row["role"] != role:
                    continue
                label = f"{row['steps']} · {'/'.join(map(str, row['seeds']))} | `{row['pair']}`"
                if row["results"] is None:
                    lines.append(f"| {label} | 缺项 | — | — | — | — |")
                    continue
                for key, result in row["results"].items():
                    pct = result["relative_pct"]
                    change = "未定义" if pct is None else f"{pct:+.4g}%"
                    lo, hi = result["ci95"]
                    lines.append(f"| {label} | {key} | {result['candidate']:.7g} | {result['reference']:.7g} "
                                 f"| {change} | {result['delta']:+.5g} [{lo:+.5g}, {hi:+.5g}] |")
                    label = " | "
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=stats.OUT, help="本地 Stage 7 目录，含 alignment/t4 和 alignment/t9")
    parser.add_argument("--holdout", default=HOLDOUT, help="本地留出集 JSONL")
    parser.add_argument("--out", required=True, help="尚不存在的本地输出目录")
    parser.add_argument("--allow-partial", action="store_true", help="开发预览，仅计算已齐全的教师内双种子对照")
    args = parser.parse_args(argv)
    try:
        out = local_path(args.out)
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"{out} 已存在，请指定新目录")
        report = build_report(args.root, args.holdout, allow_partial=args.allow_partial)
        files = {"cross_teacher.json": json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                 "cross_teacher.md": markdown(report)}
        out.mkdir(parents=True, exist_ok=False)
        for name, text in files.items():
            with (out / name).open("x", encoding="utf-8") as stream:
                stream.write(text)
            print(out / name)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

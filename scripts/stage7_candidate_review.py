"""新增模型的独立 AI 结构复评。仅用 CPU，每图一次，不能作为真人评分。

python -B scripts/stage7_candidate_review.py build --models full vel_s681_800 --batches 6 --out study
python -B scripts/stage7_candidate_review.py summary --key study/admin/key.json --ratings replies/*.tsv --out report

只分发 packages 下各自的单批目录，保留原包。每批收回一份填写后的 Bxxx.tsv。
管理员保管 admin、原始输入、回件与报告。按 --models 顺序给出所有两两对照，差值为后者减前者。
"""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from itertools import combinations
import io
import json
from operator import itemgetter
from pathlib import Path
import re
import secrets
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from . import stage7_images as images, structure_blind as blind
else:
    import stage7_images as images
    import structure_blind as blind


SCHEMA = "stage7-candidate-ai-v1"
CATEGORIES = ("people", "objects", "scenes")
GRADES = ("0", "1", "2", "3", "NA")
RUBRIC = """逐张独立做 AI 结构审阅，不猜来源，不比较图片。按页码和从左到右、从上到下的顺序，
用图上编号对应 focus.tsv 的观察重点，只依据可见结构，区分透视、遮挡和真正的错误。
0 结构正常，1 轻微局部异常，2 明确结构错误，3 主体不可用，NA 无法判断。
单纯模糊或偏离指令不直接算畸变。重点缺失、被遮挡或模糊到无法核实时用 NA，解释原因。
在 B 开头的 TSV 副本中保留首行和编号，逐行用制表符分隔编号、等级、简短中文视觉理由。
每张都须写明部位和具体依据，包括正常和 NA。仅返回该 TSV。
"""


@contextmanager
def _output(out, *protected):
    old = [images.OUT.parent / name for name in ("ai_review", "repeat", "blind")]
    if any(Path(out).resolve().is_relative_to(p.resolve()) for p in (images.OUT, *old, *protected)):
        raise ValueError("请指定独立的新目录")
    out = blind._new_output(out)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "result"
        dest.mkdir(mode=0o700)
        yield dest, Path(tmp) / "manifest.jsonl"
        dest.rename(out)


def _audit(models, manifest):
    if len(set(models)) != len(models) or len(models) < 2 or any(not m.replace("_", "").isalnum() for m in models):
        raise ValueError("至少指定两个不同的合法模型名")
    # stage7_images validates the full prompts × seeds grid, sidecars, pixel properties and uniqueness.
    if not __debug__:
        raise ValueError("出图核验需要启用 Python 断言，请去掉 -O")
    try:
        images.validate(models, manifest)
    except AssertionError as exc:
        raise ValueError(f"出图核验失败 {exc}") from exc
    rows = images.read(manifest)
    settings = {}
    for model in models:
        folder = images.OUT / model
        config = folder / "settings.json"
        run = blind._parse(config.read_bytes(), config)
        expected = dict(model=model, seeds=list(images.SEEDS), side=512, steps=20, cfg=4, batch=1, dtype="bf16")
        if any(run.get(k) != v for k, v in expected.items()):
            raise ValueError(f"{model} 出图参数不符")
        settings[model] = images.digest(config)
        subset = [r for r in rows if r["model"] == model]
        recorded = images.read(folder / "manifest.jsonl")
        order = itemgetter("prompt_id", "seed")
        if len(subset) != 240 or sorted(recorded, key=order) != sorted(subset, key=order):
            raise ValueError(f"{model} 清单与全量核验不符")
    private = set(models) | set(map(str, images.SEEDS)) | {r["prompt_id"] for r in rows}
    for row in rows:
        focus = row["focus"]
        if (not row["prompt_id"].startswith(row["category"] + "-") or not isinstance(focus, str)
                or not focus.strip() or "\t" in focus or focus.splitlines() != [focus]
                or private.intersection(re.findall(r"[a-zA-Z0-9_-]+", focus))):
            raise ValueError(f"类别或观察重点异常 {row['prompt_id']}")
    return dict(rows=rows, settings_sha256=settings, manifest_sha256=images.digest(manifest),
                prompts_sha256=images.digest(images.SOURCE))


def _split(rows, batches):
    if not 1 <= batches <= len(rows):
        raise ValueError("批次数须在 1 和图片总数之间")
    rng = secrets.SystemRandom()
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["model"], r["category"], r["difficulty"], r["seed"]].append(i)
    parts = [[] for _ in range(batches)]
    cursor = 0
    for group in groups.values():
        rng.shuffle(group)
        for index in group:
            parts[cursor % batches].append(index)
            cursor += 1
    rng.shuffle(parts)
    for part in parts:
        rng.shuffle(part)
        yield part


def _package(folder, rows, part, font):
    folder.mkdir()
    token = secrets.token_hex(6)
    entries, focus = [], []
    for start in range(0, len(part), 16):
        sheet = Image.new("RGB", (2080, 2176), "#f6f6f6")
        pen = ImageDraw.Draw(sheet)
        for tile, index in enumerate(part[start:start + 16]):
            row = rows[index]
            code = f"{token}-{start + tile + 1:03}"
            entries.append([code, index])
            focus.append(f"{code}\t{row['focus']}\n")
            x, y = 520 * (tile % 4), 544 * (tile // 4)
            raw = (images.ROOT / row["image_path"]).read_bytes()
            if blind._digest(raw) != row["image_sha256"]:
                raise ValueError(f"制图时源图变化 {code}")
            with Image.open(io.BytesIO(raw)) as image:
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError(f"非单帧图片 {code}")
                sheet.paste(image, (x + 4, y + 28))
            pen.text((x + 5, y + 3), code, font=font, fill="#162237")
        sheet.save(folder / f"{start // 16 + 1:03}.png", compress_level=2)
    images.write(folder / "focus.tsv", "".join(focus))
    images.write(folder / "REVIEW.txt", RUBRIC)
    return dict(entries=entries, files={p.name: images.digest(p) for p in folder.iterdir()})


def build(models, out, batches=6):
    with _output(out) as (dest, manifest):
        key = dict(schema=SCHEMA, models=list(models), batches={}, **_audit(models, manifest))
        admin, packages = dest / "admin", dest / "packages"
        admin.mkdir(mode=0o700)
        packages.mkdir()
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
        for number, part in enumerate(_split(key["rows"], batches), 1):
            name = f"B{number:03}"
            key["batches"][name] = _package(packages / name, key["rows"], part, font)
        key["study_id"] = blind._study_id(key)
        blind._write_json(admin / "key.json", key)
        (admin / "key.json").chmod(0o600)
        for name, batch in key["batches"].items():
            header = f"{key['study_id']}\t{name}\n"
            images.write(packages / name / f"{name}.tsv", header + "".join(
                f"{code}\t\t\n" for code, _ in batch["entries"]))
    return len(key["rows"])


def _collect(key, packages, paths):
    submissions, observations = {}, []
    for path in map(Path, paths):
        raw = path.read_bytes()
        lines = raw.decode("utf-8-sig").splitlines()
        header = lines[0].split("\t") if lines else []
        if len(header) != 2 or header[0] != key["study_id"] or header[1] not in key["batches"]:
            raise ValueError(f"{path} 轮次或批次不符")
        name = header[1]
        if name in submissions:
            raise ValueError(f"{path} 重复批次 {name}")
        batch = key["batches"][name]
        for file, sha in batch["files"].items():
            if images.digest(packages / name / file) != sha:
                raise ValueError(f"{name}/{file} 评审材料变化")
        submissions[name] = dict(file=path.name, sha256=blind._digest(raw))
        pending = {code: (i, idx) for i, (code, idx) in enumerate(batch["entries"])}
        for line_no, line in enumerate(lines[1:], 2):
            fields = line.split("\t")
            if (len(fields) != 3 or fields[0] not in pending or fields[1] not in GRADES
                    or not fields[2].strip()):
                raise ValueError(f"{path} 第 {line_no} 行盲码、等级或理由无效或重复")
            code, grade, reason = fields
            pos, index = pending.pop(code)
            observations.append(dict(key["rows"][index], code=code, batch=name, page=pos // 16 + 1,
                                     tile=pos % 16 + 1, study_id=key["study_id"], human=False,
                                     ai_severity=grade, reason=reason.strip()))
        if pending:
            raise ValueError(f"{name} 缺少 {len(pending)} 条评分")
    if submissions.keys() != key["batches"].keys():
        raise ValueError(f"缺少批次 {sorted(key['batches'].keys() - submissions.keys())}")
    return observations, submissions


def _draws(indices, *cells):
    # Collapse both seeds before drawing prompts. All models share the same indices.
    per_prompt = np.stack(cells, axis=-1).sum(axis=1)
    return per_prompt.sum(axis=0), per_prompt[indices].sum(axis=1)


def _interval(numerator, denominator):
    keep = denominator > 0
    if not keep.any():
        return None
    return np.quantile(numerator[keep] / denominator[keep], [.025, .975]).tolist()


def summarize(rows, models, draws=10000, seed=83011):
    if draws < 1 or seed < 0:
        raise ValueError("重采样次数须为正，种子须非负")
    scores = {(r["prompt_id"], r["seed"], r["model"]): r["ai_severity"] for r in rows}
    groups = {cat: sorted({r["prompt_id"] for r in rows if r["category"] == cat}) for cat in CATEGORIES}
    rng = np.random.default_rng(seed)
    result = {}
    for cat in (*groups, "overall"):
        ids, parts = [], []
        for group in (groups.values() if cat == "overall" else [groups[cat]]):
            parts.append(rng.integers(len(ids), len(ids) + len(group), size=(draws, len(group))))
            ids.extend(group)
        indices = np.hstack(parts)
        total = len(ids) * len(images.SEEDS)
        block = result[cat] = dict(prompts=len(ids), models={}, comparisons=[])
        failed, judged = {}, {}
        for model in models:
            grades = np.array([[scores[p, s, model] for s in images.SEEDS] for p in ids])
            failed[model] = np.isin(grades, ("2", "3"))
            judged[model] = grades != "NA"
            counts, sample = _draws(indices, failed[model], judged[model])
            severe, valid = map(int, counts)
            distribution = Counter(grades.flat)
            block["models"][model] = dict(
                counts={g: distribution[g] for g in GRADES}, n=total, judged=valid, severe=severe,
                rate=blind._ratio(severe, valid), ci95=_interval(*sample.T),
                valid_draws=int(np.count_nonzero(sample[:, 1])), lower=severe / total,
                upper=(severe + total - valid) / total)
        for a, b in combinations(models, 2):
            both = judged[a] & judged[b]
            x, y = failed[a], failed[b]
            counts, sample = _draws(indices, both & ~x & ~y, both & ~x & y, both & x & ~y, both & x & y)
            pair = blind._summarize_pairs((a, b), total, counts, sample)
            passed, added, fixed, failed_both = sample.T
            pair["repair_rate_ci95"] = _interval(fixed, fixed + failed_both)
            pair["new_failure_rate_ci95"] = _interval(added, passed + added)
            left, right = block["models"][a], block["models"][b]
            # Extreme assignments keep each known endpoint, including singly judged pairs.
            pair.update(lower=right["lower"] - left["upper"], upper=right["upper"] - left["lower"])
            block["comparisons"].append(pair)
    return result


def aggregate(key_path, ratings, out, draws=10000, seed=83011):
    key_path = Path(key_path)
    key = blind._parse(key_path.read_bytes(), key_path)
    if not isinstance(key, dict) or key.get("schema") != SCHEMA:
        raise ValueError("管理员密钥版本错误")
    study_id = key.pop("study_id", None)
    if study_id != blind._study_id(key):
        raise ValueError("管理员密钥校验失败")
    key["study_id"] = study_id
    indices = [idx for b in key["batches"].values() for _, idx in b["entries"]]
    if sorted(indices) != list(range(len(key["rows"]))):
        raise ValueError("分批映射未完整覆盖清单")
    packages = key_path.parent.parent / "packages"
    with _output(out, packages) as (dest, manifest):
        snapshot = _audit(key["models"], manifest)
        if any(key[k] != v for k, v in snapshot.items()):
            raise ValueError("原始清单、图片或出图设置已变化")
        rows, submissions = _collect(key, packages, ratings)
        report = summarize(rows, key["models"], draws, seed)
        images.write(dest / "observations.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        report["protocol"] = dict(
            schema=SCHEMA, study_id=key["study_id"], human=False, ratings=submissions,
            manifest_sha256=key["manifest_sha256"], observations_sha256=images.digest(dest / "observations.jsonl"),
            draws=draws, seed=seed, bootstrap="类别内整条提示词有放回重抽，保留两个种子及全部模型，取有效抽样的 2.5% 和 97.5% 分位。",
            primary="每图一次 AI 观察。2、3 计错误，排除 NA。配对仅限双方可判，差值为目标减来源。零分母记 null。",
            paired="修复率以来源错误数为分母，新增率以来源非错误数为分母。配对 ci95 为差值区间。",
            sensitivity="lower、upper 以全样本为分母，分别取 NA 全正常和全错误。差值下界取目标下界减来源上界，上界反之。")
        blind._write_json(dest / "summary.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    pack = sub.add_parser("build")
    pack.add_argument("--models", nargs="+", required=True)
    pack.add_argument("--batches", type=int, default=6)
    collect = sub.add_parser("summary")
    collect.add_argument("--key", type=Path, required=True)
    collect.add_argument("--ratings", type=Path, nargs="+", required=True)
    collect.add_argument("--draws", type=int, default=10000)
    collect.add_argument("--seed", type=int, default=83011)
    for cmd in (pack, collect):
        cmd.add_argument("--out", type=Path, required=True, help="独立的新目录")
    args = parser.parse_args(argv)
    try:
        if args.action == "build":
            n = build(args.models, args.out, args.batches)
            print(f"{n} 张，{args.batches} 批。仅分发 {args.out / 'packages'} 下各自的单批目录。")
        else:
            aggregate(args.key, args.ratings, args.out, args.draws, args.seed)
            print(f"管理员逐图观察与汇总见 {args.out}")
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

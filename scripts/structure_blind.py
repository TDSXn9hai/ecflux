"""三人结构盲评，CPU 运行，仅依赖 Pillow 和 NumPy。

python scripts/structure_blind.py build --manifest images.jsonl --out study
python scripts/structure_blind.py aggregate --key study/admin/key.json \
    --ratings R1.json R2.json R3.json --out report

每人只发 packages/ 下自己的一个 ZIP。完整解压后打开 index.html。
提示词和观察重点将原样展示，发包前请确认文字和图片中没有身份线索。
管理员保管密钥、原始清单和回收结果，线下核实三人独立完成。
"""

import argparse
import hashlib
import html
import io
import itertools
import json
import re
import secrets
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("base", "pruned", "full", "cloud")
REVIEWERS = ("R1", "R2", "R3")
SCHEMA = "structure-human-v1"
SCORES = ("structure", "clarity", "adherence")
NA = "NA"
PROMPT_FIELDS = ("category", "difficulty", "prompt", "focus")
FIELDS = ("prompt_id", *PROMPT_FIELDS, "seed", "model", "image_path", "image_sha256")


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"重复 JSON 字段 {name!r}")
        result[name] = value
    return result


def _parse(data, location):
    try:
        return json.loads(data, object_pairs_hook=_unique_object)
    except ValueError as exc:
        raise ValueError(f"{location} {exc}") from exc


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _study_id(key):
    # Binds exports to the exact private mapping, including its fresh random IDs.
    return _digest(json.dumps(key, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def _check_rows(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("清单为空或格式错误")
    prompts, groups = {}, defaultdict(set)
    for line, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not row.keys() >= set(FIELDS):
            raise ValueError(f"第 {line} 条清单字段不全，需要 {', '.join(FIELDS)}")
        for field in ("prompt_id", *PROMPT_FIELDS, "model", "image_path", "image_sha256"):
            value = row[field]
            if field == "prompt_id" and type(value) is int:
                continue
            if field == "focus" and isinstance(value, list) and value and all(
                    isinstance(v, str) and v.strip() for v in value):
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"第 {line} 条 {field} 无效")
        pid, seed, model = row["prompt_id"], row["seed"], row["model"]
        if type(seed) is not int or seed < 0 or model not in MODELS:
            raise ValueError(f"第 {line} 条 seed 或 model 无效")
        if not re.fullmatch("[0-9a-fA-F]{64}", row["image_sha256"]):
            raise ValueError(f"第 {line} 条 image_sha256 无效")
        metadata = tuple(row[field] for field in PROMPT_FIELDS)
        if prompts.setdefault(pid, metadata) != metadata:
            raise ValueError(f"prompt_id={pid!r} 的提示词、类别、难度或观察重点不一致")
        if model in groups[pid, seed]:
            raise ValueError(f"重复样本 {(pid, seed, model)}")
        groups[pid, seed].add(model)
    models = set.union(*groups.values())
    if len(models) < 2:
        raise ValueError("配对评测至少需要两个模型")
    for pair, present in groups.items():
        if present != models:
            raise ValueError(f"{pair} 缺少配对模型 {sorted(models - present)}")
    return [model for model in MODELS if model in models]


def read_manifest(manifest):
    raw = Path(manifest).read_bytes()
    rows = [_parse(line, f"{manifest}:{i}") for i, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1)
            if line.strip()]
    _check_rows(rows)
    return [{field: row[field] for field in FIELDS} for row in rows], _digest(raw)


def _clean_image(row, dest):
    path = ROOT / row["image_path"]
    raw = path.read_bytes()
    if _digest(raw) != row["image_sha256"].lower():
        raise ValueError(f"{path} 与 image_sha256 不符")
    with Image.open(io.BytesIO(raw)) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"{path} 需要单帧图片")
        oriented = ImageOps.exif_transpose(image)
        rgba = oriented.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        rgb.save(dest, format="PNG")


def _assignments(n):
    rng = secrets.SystemRandom()
    orders = []
    for _ in REVIEWERS:
        order = list(range(n))
        rng.shuffle(order)
        # Tiny pilot sets can have fewer permutations than reviewers.
        while n >= 3 and order in orders:
            rng.shuffle(order)
        orders.append(order)
    return {reviewer: [{"id": secrets.token_hex(16), "index": i} for i in order]
            for reviewer, order in zip(REVIEWERS, orders)}


def _write_package(path, template, key, reviewer, cache):
    items = []
    with ZipFile(path, "x") as archive:
        for entry in key["assignments"][reviewer]:
            token, index = entry["id"], entry["index"]
            row = key["rows"][index]
            items.append(dict(id=token, prompt=row["prompt"], focus=row["focus"]))
            # ZipInfo uses a constant timestamp. Even the member order is blinded.
            archive.writestr(ZipInfo(f"images/{token}.png"), (cache / str(index)).read_bytes())
        payload = dict(schema=SCHEMA, study_id=key["study_id"], reviewer=reviewer, items=items)
        encoded = json.dumps(payload, ensure_ascii=False).replace("<", r"\u003c")
        archive.writestr(ZipInfo("index.html"), template.replace("__STUDY_DATA__", encoded).encode())


def _new_output(out):
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise ValueError(f"{out} 已存在，请指定新的输出目录")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def build(manifest, out):
    rows, digest = read_manifest(manifest)
    out = _new_output(out)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    key = dict(schema=SCHEMA, manifest_sha256=digest, rows=rows, assignments=_assignments(len(rows)))
    key["study_id"] = _study_id(key)
    with TemporaryDirectory(dir=out.parent) as tmp:
        cache = Path(tmp)
        for i, row in enumerate(rows):
            _clean_image(row, cache / str(i))
        dest = cache / "study"
        admin, packages = dest / "admin", dest / "packages"
        admin.mkdir(parents=True, mode=0o700)
        packages.mkdir()
        _write_json(admin / "key.json", key)
        (admin / "key.json").chmod(0o600)
        for reviewer in REVIEWERS:
            _write_package(packages / f"{reviewer}.zip", template, key, reviewer, cache)
        dest.rename(out)
    return len(rows)


def _load_key(path):
    key = _parse(Path(path).read_bytes(), path)
    if not isinstance(key, dict) or key.get("schema") != SCHEMA:
        raise ValueError("密钥版本无效")
    study_id = key.pop("study_id", None)
    if study_id != _study_id(key):
        raise ValueError("密钥校验失败，映射或清单已改变")
    key["study_id"] = study_id
    models = _check_rows(key["rows"])
    assignments = key["assignments"]
    if not isinstance(assignments, dict) or set(assignments) != set(REVIEWERS):
        raise ValueError("密钥缺少三人分配")
    seen = set()
    for entries in assignments.values():
        indices = []
        for entry in entries:
            token, index = entry["id"], entry["index"]
            if not re.fullmatch("[0-9a-f]{32}", token) or token in seen or type(index) is not int:
                raise ValueError("密钥中存在无效或重复盲码")
            seen.add(token)
            indices.append(index)
        if sorted(indices) != list(range(len(key["rows"]))):
            raise ValueError("密钥分配未完整覆盖清单")
    return key, models


def _read_ratings(key, paths):
    votes = {}
    hashes = {}
    for path in paths:
        raw = Path(path).read_bytes()
        doc = _parse(raw, path)
        if (not isinstance(doc, dict) or set(doc) != {"schema", "study_id", "reviewer", "ratings"}
                or doc["schema"] != SCHEMA or doc["study_id"] != key["study_id"]):
            raise ValueError(f"{path} 需要本批次的完整真人评审导出文件")
        reviewer = doc["reviewer"]
        if reviewer not in REVIEWERS or reviewer in votes:
            raise ValueError(f"{path} 未知或重复评审编号")
        mapping = {e["id"]: e["index"] for e in key["assignments"][reviewer]}
        if not isinstance(doc["ratings"], list):
            raise ValueError(f"{path} ratings 需要数组")
        votes[reviewer] = {}
        hashes[reviewer] = _digest(raw)
        for vote in doc["ratings"]:
            if not isinstance(vote, dict) or set(vote) != {"id", *SCORES}:
                raise ValueError(f"{path} 评分字段错误")
            token = vote["id"]
            if not isinstance(token, str) or token not in mapping:
                raise ValueError(f"{path} 未知、串包或重复盲码 {token!r}")
            index = mapping.pop(token)
            for field in SCORES:
                value = vote[field]
                if field == "structure" and value == NA:
                    continue
                if type(value) is not int or value not in range(4):
                    raise ValueError(f"{path} 盲码 {token} 的 {field} 无效")
            votes[reviewer][index] = {field: vote[field] for field in SCORES}
        if mapping:
            raise ValueError(f"{path} 缺少 {len(mapping)} 张评分")
    if set(votes) != set(REVIEWERS):
        raise ValueError("必须收齐三份独立评审结果")
    return [[votes[r][i] for r in REVIEWERS] for i in range(len(key["rows"]))], hashes


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _decision(row, votes):
    scores = [vote["structure"] for vote in votes]
    na = scores.count(NA)
    fail = sum(s in (2, 3) for s in scores)
    passed = 3 - na - fail
    if fail >= 2:
        status = "fail"
    elif passed >= 2:
        status = "pass"
    else:
        status = "unjudgeable" if na >= 2 else "split"
    return {**row, "votes": dict(zip(REVIEWERS, votes)), "fail_votes": fail, "pass_votes": passed,
            "na_votes": na, "status": status}


def _agreement(items):
    """Pairwise available cases and complete-case Fleiss' kappa at threshold 2."""
    pairs = {}
    scores = [[vote["structure"] for vote in item["votes"].values()] for item in items]
    for a, b in itertools.combinations(range(3), 2):
        valid = [(s[a], s[b]) for s in scores if NA not in (s[a], s[b])]
        n = len(valid)
        exact = sum(x == y for x, y in valid)
        binary = sum((x >= 2) == (y >= 2) for x, y in valid)
        pairs[f"{REVIEWERS[a]}-{REVIEWERS[b]}"] = dict(n=n, exact=_ratio(exact, n),
                                                        binary=_ratio(binary, n))
    counts = [i["fail_votes"] for i in items if not i["na_votes"]]
    n = len(counts)
    unanimous = sum(k in (0, 3) for k in counts)
    # With three votes, a 2:1 split has one agreeing pair out of three.
    observed = _ratio(3 * unanimous + n - unanimous, 3 * n)
    kappa = None
    if n and 0 < sum(counts) < 3 * n:
        p = sum(counts) / (3 * n)
        chance = p**2 + (1 - p)**2
        kappa = (observed - chance) / (1 - chance)
    return dict(pairwise=pairs, complete_n=n, unanimous_binary_n=unanimous,
                observed_binary=observed, fleiss_kappa_binary=kappa)


def _model_summary(items):
    total = len(items)
    counts = Counter(item["status"] for item in items)
    failed, passed = counts["fail"], counts["pass"]
    decided = failed + passed
    na_votes = sum(i["na_votes"] for i in items)
    result = dict(total=total, decided=decided, failed=failed, passed=passed,
                  failure_rate=_ratio(failed, decided), unresolved=total - decided,
                  unresolved_rate=(total - decided) / total, split=counts["split"],
                  unjudgeable=counts["unjudgeable"], unjudgeable_rate=counts["unjudgeable"] / total,
                  votes_total=3 * total, na_votes=na_votes, na_vote_rate=na_votes / (3 * total),
                  any_na=sum(i["na_votes"] > 0 for i in items),
                  sensitivity_all_pass=failed / total, sensitivity_all_fail=(total - passed) / total,
                  agreement=_agreement(items))
    for field in SCORES:
        values = [v[field] for i in items for v in i["votes"].values() if v[field] != NA]
        result[field] = dict(n=len(values), counts_0_to_3=[values.count(k) for k in range(4)],
                             mean=_ratio(sum(values), len(values)))
    return result


def _summarize_pairs(pair, total, counts, draws):
    # Each count vector contains all shared, decidable seed pairs in one draw.
    both_pass, new, repairs, both_fail = map(int, counts)
    n = both_pass + new + repairs + both_fail
    valid = draws.sum(axis=1) > 0
    sample = draws[valid]
    bounds = None
    if len(sample):
        deltas = (sample[:, 1] - sample[:, 2]) / sample.sum(axis=1)
        bounds = np.quantile(deltas, [0.025, 0.975]).tolist()
    return dict(source=pair[0], target=pair[1], total=total, paired_n=n, excluded=total - n,
                both_pass=both_pass, both_fail=both_fail, repairs=repairs, new_failures=new,
                source_failed=both_fail + repairs, source_passed=both_pass + new,
                repair_rate=_ratio(repairs, both_fail + repairs), new_failure_rate=_ratio(new, both_pass + new),
                source_failure_rate=_ratio(both_fail + repairs, n), target_failure_rate=_ratio(both_fail + new, n),
                failure_rate_delta=_ratio(new - repairs, n), ci95=bounds, valid_draws=len(sample))


def _scope(items, models, pairs, counts, samples, prompts):
    total = len(items) // len(models)
    return dict(prompts=prompts, requests=total, agreement=_agreement(items),
                models={m: _model_summary([i for i in items if i["model"] == m]) for m in models},
                comparisons=[_summarize_pairs(pair, total, counts[j], samples[:, j])
                             for j, pair in enumerate(pairs)])


def summarize(items, models, draws, seed):
    """Stratify by category, drawing prompt clusters once for all contrasts."""
    if type(draws) is not int or draws < 1 or type(seed) is not int or seed < 0:
        raise ValueError("重采样次数须为正整数，随机种子须为非负整数")
    rng = np.random.default_rng(seed)
    pairs = list(itertools.combinations(models, 2))
    categories = defaultdict(list)
    for item in items:
        categories[item["category"]].append(item)
    overall_counts = np.zeros((len(pairs), 4), dtype=np.int64)
    overall_samples = np.zeros((draws, len(pairs), 4), dtype=np.int64)
    by_category = {}
    for category, group in sorted(categories.items()):
        clusters = defaultdict(lambda: defaultdict(dict))
        for i in group:
            clusters[i["prompt_id"]][i["seed"]][i["model"]] = i["status"]
        n = len(clusters)
        counts = np.zeros((n, len(pairs), 4), dtype=np.int64)
        for k, pid in enumerate(sorted(clusters, key=repr)):
            for status in clusters[pid].values():
                for j, (a, b) in enumerate(pairs):
                    if status[a] in ("pass", "fail") and status[b] in ("pass", "fail"):
                        cell = 2 * (status[a] == "fail") + (status[b] == "fail")
                        counts[k, j, cell] += 1
        # Multinomial multiplicities are equivalent to n independent draws with
        # replacement. A missing pair contributes zero, without losing the prompt.
        weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
        samples = (weights @ counts.reshape(n, -1)).reshape(overall_samples.shape)
        observed = counts.sum(axis=0)
        by_category[category] = _scope(group, models, pairs, observed, samples, n)
        overall_counts += observed
        overall_samples += samples
    n_prompts = sum(scope["prompts"] for scope in by_category.values())
    return dict(overall=_scope(items, models, pairs, overall_counts, overall_samples, n_prompts),
                by_category=by_category)


def _markdown(report):
    def fmt(value, spec=".2%"):
        return format(value, spec) if value is not None else "无定义"

    protocol = report["protocol"]
    lines = ["# 结构盲评汇总", "", protocol["primary"] + protocol["unresolved"], "",
             protocol["paired"] + protocol["bootstrap"],
             f"共重采样 {protocol['draws']} 次，种子 {protocol['seed']}。", "",
             "差值与区间以百分点表示。敏感性范围取所有未决图分别计通过和失败的结果。"]
    for title, scope in [("总体", report["overall"]), *report["by_category"].items()]:
        title = html.escape(" ".join(title.splitlines()))
        agreement = scope["agreement"]
        lines.extend(["", f"## {title}", "",
                      f"{scope['prompts']} 条提示词，每个模型 {scope['requests']} 张图。"
                      f"三票均有效的图片共 {agreement['complete_n']} 张，"
                      f"二元 Fleiss κ 为 {fmt(agreement['fleiss_kappa_binary'], '.3f')}。", "",
                      "| 模型 | 失败/可判 | 失败率 | 无法判断图 | 分歧图 | 无法判断票/总票 | 敏感性范围 | 清晰度均分 | 指令符合度均分 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for model, r in scope["models"].items():
            lines.append(f"| {model} | {r['failed']}/{r['decided']} | {fmt(r['failure_rate'])} | "
                         f"{r['unjudgeable']} | {r['split']} | {r['na_votes']}/{r['votes_total']} | "
                         f"{fmt(r['sensitivity_all_pass'])} 至 {fmt(r['sensitivity_all_fail'])} | "
                         f"{r['clarity']['mean']:.2f} | {r['adherence']['mean']:.2f} |")
        lines.extend(["", "| 来源 → 目标 | 可判配对/总数 | 修复/来源失败 | 新增/来源通过 | 差值 | 95% 区间 | 有效抽样 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for r in scope["comparisons"]:
            ci = " 至 ".join(f"{100 * x:.2f}" for x in r["ci95"]) if r["ci95"] else "无定义"
            delta = r["failure_rate_delta"]
            diff = f"{100 * delta:+.2f}" if delta is not None else "无定义"
            lines.append(f"| {r['source']} → {r['target']} | {r['paired_n']}/{r['total']} | "
                         f"{r['repairs']}/{r['source_failed']} | {r['new_failures']}/{r['source_passed']} | "
                         f"{diff} | {ci} | {r['valid_draws']} |")
    return "\n".join(lines) + "\n"


def aggregate(key, ratings, out, draws=10000, seed=20261228, manifest=None):
    private, models = _load_key(key)
    if manifest is not None and read_manifest(manifest) != (private["rows"], private["manifest_sha256"]):
        raise ValueError("清单与密钥不符")
    votes, hashes = _read_ratings(private, ratings)
    items = [_decision(row, v) for row, v in zip(private["rows"], votes)]
    report = summarize(items, models, draws, seed)
    report["protocol"] = dict(
        schema=SCHEMA, study_id=private["study_id"], manifest_sha256=private["manifest_sha256"],
        ratings_sha256=hashes, reviewers=list(REVIEWERS), draws=draws, seed=seed,
        primary="结构 2 或 3 至少两票为失败，0 或 1 至少两票为通过。失败率为失败数除以可判定数。",
        unresolved="至少两票 NA 记 unjudgeable，一票 NA 且其余票分裂记 split。敏感性分析将二者全计通过或全计失败。",
        secondary="清晰度、指令符合度独立按 0 至 3 由差到好。各维度按有效票报告分布和均值。",
        agreement="成对一致率排除该对含 NA 的图。Fleiss κ 仅用三票均有效的二元判定。",
        paired="同提示词同种子两端均可判才入分母。差值为目标减来源，修复率和新增率分别以来源失败数和通过数为分母。",
        bootstrap="按类别分层，有放回抽取同数 prompt_id，保留全部模型及种子。汇总配对计数后计算差值，取有效抽样的 2.5% 和 97.5% 分位。",
        undefined="零分母和未定义的一致性记 null。区间不使用零分母抽样，valid_draws 为有效次数。")
    out = _new_output(out)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "report"
        dest.mkdir(mode=0o700)
        _write_json(dest / "summary.json", report)
        (dest / "summary.md").write_text(_markdown(report), encoding="utf-8")
        with (dest / "items.jsonl").open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
        dest.rename(out)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("build", help="构建三份独立离线包和管理员密钥")
    pack.add_argument("--manifest", required=True, type=Path, help="JSONL，图片路径相对仓库根或为绝对路径")
    collect = sub.add_parser("aggregate", help="校验三份结果，生成管理员汇总和逐图明细")
    collect.add_argument("--key", required=True, type=Path)
    collect.add_argument("--ratings", required=True, type=Path, nargs=3, metavar="JSON")
    collect.add_argument("--manifest", type=Path, help="额外核对原始清单内容与 SHA-256")
    collect.add_argument("--draws", type=int, default=10000, help="配对重采样次数，默认 10000")
    collect.add_argument("--seed", type=int, default=20261228, help="重采样种子，默认 20261228")
    for cmd in (pack, collect):
        cmd.add_argument("--out", type=Path, required=True, help="新建输出目录")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            n = build(args.manifest, args.out)
            print(f"每包 {n} 张。每人仅分发 {args.out / 'packages'} 下一个 ZIP，admin/key.json 仅管理员保管。")
        else:
            report = aggregate(args.key, args.ratings, args.out, args.draws, args.seed, args.manifest)
            print(f"已校验三份结果，共 {report['overall']['requests']} 组。管理员报告见 {args.out}")
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

"""汇总 scripts/run_bench.sh 的结果为 <root>/summary.json 与 summary.md（表2 / 表3）。

GenEval：按官方 summary_scores 的口径，先对每个 tag 求正确率，再对 6 个 tag 取平均。
T2I-CompBench：各类别官方评测输出的逐图得分（vqa_result.json 的 answer）取平均。
"""

import argparse
import json
import os
from collections import defaultdict

MODELS = [("teacher9b", "FLUX.2 Klein 9B（教师）"), ("base4b", "FLUX.2 Klein 4B Base"),
          ("prune_only", "Ours-PruneOnly"), ("full", "Ours-Full")]
T2I = {"color": "annotation_blip", "shape": "annotation_blip", "texture": "annotation_blip",
       "spatial": "labels/annotation_obj_detection_2d", "3d_spatial": "labels/annotation_obj_detection_3d",
       "non_spatial": "annotation_clip", "numeracy": "annotation_num", "complex": "annotation_3_in_1"}
HPS = ["anime", "concept-art", "paintings", "photo"]
HPS3 = ["Characters", "Arts", "Design", "Architecture", "Animals", "Natural_Scenery", "Transportation", "Products",
        "Others", "Plants", "Food", "Science"]  # HPSv3 官方 leaderboard 的类别顺序；Overall 为 12 类均值


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def geneval(d):
    p = os.path.join(d, "results.jsonl")
    if not os.path.exists(p):
        return None
    by = defaultdict(list)
    for line in open(p):
        r = json.loads(line)
        by[r["tag"]].append(float(r["correct"]))
    tags = {k: sum(v) / len(v) for k, v in sorted(by.items())}
    return {"overall": sum(tags.values()) / len(tags), **tags}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--root", default="outputs/bench")
    root = a.parse_args().root
    res = {}
    for m, _ in MODELS:
        r = {}
        for res_ in ("512", "1024"):
            g = geneval(os.path.join(root, m, f"geneval{res_}"))
            if g:
                r[f"geneval{res_}"] = g
        t = {}
        for c, sub in T2I.items():
            v = load(os.path.join(root, m, f"t2i_{c}", sub, "vqa_result.json"))
            if v:
                t[c] = sum(float(x["answer"]) for x in v) / len(v)
        if t:
            r["t2i"] = t
        s = load(os.path.join(root, m, "coco10k", "eval", "summary.json"))
        if s:
            r["coco10k"] = {k: s[k] for k in ("fid", "clip") if k in s}
        h = {st: load(os.path.join(root, m, f"hps_{st}", "eval", "summary.json")) for st in HPS}
        h = {k: v["hps"] for k, v in h.items() if v and "hps" in v}
        if h:
            r["hpsv2"] = {**h, "mean": sum(h.values()) / len(h)}
        h3 = {c: load(os.path.join(root, m, f"hpsv3_{c}", "eval", "summary.json")) for c in HPS3}
        h3 = {k: v["hpsv3"] for k, v in h3.items() if v and "hpsv3" in v}
        if h3:
            r["hpsv3"] = {**h3, "overall": sum(h3.values()) / len(h3), "complete": len(h3) == len(HPS3)}
        for res_ in ("512", "1024"):
            e = load(os.path.join(root, m, f"eff{res_}", "summary.json"))
            if e:
                r[f"eff{res_}"] = e["efficiency"]
        res[m] = r
    json.dump(res, open(os.path.join(root, "summary.json"), "w"), indent=2, ensure_ascii=False)

    def f(x, p=4):
        return "—" if x is None else f"{x:.{p}f}"

    lines = ["| 模型 | GenEval 512 | GenEval 1024 | COCO-10k FID↓ | CLIP↑ | HPSv2↑ | HPSv3↑ | T2I 空间关系↑ | T2I 非空间↑ | T2I 复杂↑ |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for m, name in MODELS:
        r = res.get(m, {})
        t = r.get("t2i", {})
        lines.append(f"| {name} | {f(r.get('geneval512', {}).get('overall'))} | {f(r.get('geneval1024', {}).get('overall'))} | "
                     f"{f(r.get('coco10k', {}).get('fid'), 2)} | {f(r.get('coco10k', {}).get('clip'), 2)} | "
                     f"{f(r.get('hpsv2', {}).get('mean'))} | {f(r.get('hpsv3', {}).get('overall'), 2)} | {f(t.get('spatial'))} | {f(t.get('non_spatial'))} | {f(t.get('complex'))} |")
    lines += ["", "T2I-CompBench 全部类别：", "",
              "| 模型 | " + " | ".join(T2I) + " |", "|---|" + "---|" * len(T2I)]
    for m, name in MODELS:
        t = res.get(m, {}).get("t2i", {})
        lines.append(f"| {name} | " + " | ".join(f(t.get(c)) for c in T2I) + " |")
    lines += ["", "HPSv3 benchmark（HPDv3，12 类各 250 条，seed 42 抽样，512px）：", "",
              "| 模型 | Overall | " + " | ".join(c.replace("_", " ") for c in HPS3) + " |", "|---|---|" + "---|" * len(HPS3)]
    for m, name in MODELS:
        h3 = res.get(m, {}).get("hpsv3", {})
        lines.append(f"| {name} | {f(h3.get('overall'), 2)} | " + " | ".join(f(h3.get(c), 2) for c in HPS3) + " |")
    lines += ["", "GenEval 512px 各子项：", ""]
    tags = sorted({k for m, _ in MODELS for k in res.get(m, {}).get("geneval512", {}) if k != "overall"})
    lines += ["| 模型 | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
    for m, name in MODELS:
        g = res.get(m, {}).get("geneval512", {})
        lines.append(f"| {name} | " + " | ".join(f(g.get(k)) for k in tags) + " |")
    lines += ["", "效率（A800，bf16，20 步）：", "", "| 模型 | 分辨率 | " + " | ".join(
        sorted({k for m, _ in MODELS for r_ in ("512", "1024") for k in res.get(m, {}).get(f"eff{r_}", {})})) + " |"]
    keys = sorted({k for m, _ in MODELS for r_ in ("512", "1024") for k in res.get(m, {}).get(f"eff{r_}", {})})
    lines.append("|---|---|" + "---|" * len(keys))
    for m, name in MODELS:
        for r_ in ("512", "1024"):
            e = res.get(m, {}).get(f"eff{r_}")
            if e:
                lines.append(f"| {name} | {r_} | " + " | ".join(f(e.get(k), 3) if isinstance(e.get(k), float) else str(e.get(k))
                                                                for k in keys) + " |")
    open(os.path.join(root, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

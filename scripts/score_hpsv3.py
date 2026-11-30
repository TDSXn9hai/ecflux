"""HPSv3（MizzenAI/HPSv3，Qwen2-VL-7B 奖励模型）打分。须在 .venv-hpsv3 中运行（transformers 4.45.2）。

python scripts/score_hpsv3.py --images outputs/bench/full/hpsv3_Arts --out outputs/bench/full/hpsv3_Arts/eval
读取 generate.py 的 index.jsonl（prompt / path），分数取奖励头输出的均值 μ（logits[:, 0]，与官方 benchmark.py 一致）。
产物：<out>/per_prompt.jsonl、<out>/summary.json（{"hpsv3": 均值, "hpsv3_std": 标准差, "n": 张数}）。
"""

import argparse
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "weights", "hpsv3")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    import torch
    from hpsv3 import HPSv3RewardInferencer
    from hpsv3.inference import _MODEL_CONFIG_PATH

    # 官方配置的 model_name_or_path 指向 HF 上的 Qwen/Qwen2-VL-7B-Instruct；改为本地目录，离线加载
    cfg = open(os.path.join(_MODEL_CONFIG_PATH, "HPSv3_7B.yaml")).read().replace(
        '"Qwen/Qwen2-VL-7B-Instruct"', f'"{W}/Qwen2-VL-7B-Instruct"')
    os.makedirs(a.out, exist_ok=True)
    cfg_path = os.path.join(a.out, "HPSv3_7B_local.yaml")
    open(cfg_path, "w").write(cfg)
    inf = HPSv3RewardInferencer(cfg_path, os.path.join(W, "HPSv3", "HPSv3.safetensors"), device=a.device)

    rows = [json.loads(l) for l in open(os.path.join(a.images, "index.jsonl"), encoding="utf-8") if l.strip()]
    for r in rows:
        if not os.path.isabs(r["path"]):
            r["path"] = os.path.join(ROOT, r["path"])
    scores = []
    for i in range(0, len(rows), a.batch_size):
        chunk = rows[i:i + a.batch_size]
        with torch.inference_mode():
            logits = inf.reward([r["prompt"] for r in chunk], image_paths=[r["path"] for r in chunk])
        scores += logits[:, 0].float().cpu().tolist()
        if i // a.batch_size % 50 == 0:
            print(f"{i + len(chunk)}/{len(rows)}", flush=True)
    with open(os.path.join(a.out, "per_prompt.jsonl"), "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"idx": r["idx"], "k": r.get("k", 0), "prompt": r["prompt"], "hpsv3": s}, ensure_ascii=False) + "\n")
    summary = {"hpsv3": sum(scores) / len(scores), "hpsv3_std": statistics.pstdev(scores), "n": len(scores)}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
